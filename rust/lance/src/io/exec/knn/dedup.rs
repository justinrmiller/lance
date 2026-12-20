// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! De-duplicate ANN candidates of an index that stores a row in several partitions.

use std::collections::HashMap;
use std::sync::Arc;

use arrow::compute::concat_batches;
use arrow_array::cast::AsArray;
use arrow_array::types::{Float32Type, UInt64Type};
use arrow_array::{RecordBatch, UInt32Array};
use datafusion::common::tree_node::TreeNodeRecursion;
use datafusion::error::{DataFusionError, Result};
use datafusion::execution::TaskContext;
use datafusion::physical_plan::coalesce_partitions::CoalescePartitionsExec;
use datafusion::physical_plan::execution_plan::{Boundedness, EmissionType};
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::physical_plan::{
    DisplayAs, DisplayFormatType, ExecutionPlan, PlanProperties, SendableRecordBatchStream,
};
use datafusion_physical_expr::{Distribution, EquivalenceProperties, Partitioning, PhysicalExpr};
use futures::{TryStreamExt, stream};
use lance_core::ROW_ID;
use lance_index::vector::DIST_COL;

/// Keeps each row id once, at its smallest distance, and returns the `fetch`
/// best rows in distance order.
///
/// A SOAR index stores a row in up to `copies` partitions, each copy encoded
/// against its own centroid, so one row can come back several times with
/// different approximate distances. Ask the ANN search for `copies * fetch`
/// candidates: a row among the best `fetch` distinct rows has at most
/// `copies * (fetch - 1)` better entries ahead of its own best entry, so that
/// entry is always among them.
#[derive(Debug)]
pub struct AnnDedupExec {
    input: Arc<dyn ExecutionPlan>,
    fetch: usize,
    properties: Arc<PlanProperties>,
}

impl AnnDedupExec {
    pub fn new(input: Arc<dyn ExecutionPlan>, fetch: usize) -> Self {
        let input: Arc<dyn ExecutionPlan> =
            if input.properties().output_partitioning().partition_count() > 1 {
                Arc::new(CoalescePartitionsExec::new(input))
            } else {
                input
            };
        let properties = Arc::new(PlanProperties::new(
            EquivalenceProperties::new(input.schema()),
            Partitioning::UnknownPartitioning(1),
            EmissionType::Final,
            Boundedness::Bounded,
        ));
        Self {
            input,
            fetch,
            properties,
        }
    }

    async fn dedup(input: SendableRecordBatchStream, fetch: usize) -> Result<RecordBatch> {
        let schema = input.schema();
        let batches: Vec<RecordBatch> = input.try_collect().await?;
        let batch = concat_batches(&schema, &batches)?;
        let column = |name: &str| {
            batch.column_by_name(name).ok_or_else(|| {
                DataFusionError::Internal(format!("AnnDedupExec input has no {name} column"))
            })
        };
        let distances = column(DIST_COL)?.as_primitive::<Float32Type>();
        let row_ids = column(ROW_ID)?.as_primitive::<UInt64Type>();

        let mut best: HashMap<u64, usize> = HashMap::with_capacity(batch.num_rows());
        for (index, row_id) in row_ids.iter().enumerate() {
            let Some(row_id) = row_id else { continue };
            best.entry(row_id)
                .and_modify(|kept| {
                    if distances
                        .value(index)
                        .total_cmp(&distances.value(*kept))
                        .is_lt()
                    {
                        *kept = index;
                    }
                })
                .or_insert(index);
        }
        let mut kept: Vec<usize> = best.into_values().collect();
        kept.sort_unstable_by(|a, b| {
            distances
                .value(*a)
                .total_cmp(&distances.value(*b))
                .then_with(|| row_ids.value(*a).cmp(&row_ids.value(*b)))
        });
        kept.truncate(fetch);
        let indices = UInt32Array::from_iter_values(kept.into_iter().map(|i| i as u32));
        Ok(arrow_select::take::take_record_batch(&batch, &indices)?)
    }
}

impl DisplayAs for AnnDedupExec {
    fn fmt_as(&self, _: DisplayFormatType, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "{}: fetch={}", self.name(), self.fetch)
    }
}

impl ExecutionPlan for AnnDedupExec {
    fn name(&self) -> &str {
        "AnnDedupExec"
    }
    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }
    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.input]
    }
    fn required_input_distribution(&self) -> Vec<Distribution> {
        vec![Distribution::SinglePartition]
    }
    fn apply_expressions(
        &self,
        _: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }
    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let [input]: [Arc<dyn ExecutionPlan>; 1] = children
            .try_into()
            .map_err(|_| DataFusionError::Internal("AnnDedupExec requires one child".into()))?;
        Ok(Arc::new(Self::new(input, self.fetch)))
    }
    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        let input = self.input.execute(partition, context)?;
        let fetch = self.fetch;
        Ok(Box::pin(RecordBatchStreamAdapter::new(
            self.schema(),
            stream::once(Self::dedup(input, fetch)),
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use arrow_array::{Float32Array, UInt64Array};
    use arrow_schema::{DataType, Field, Schema};
    use datafusion::datasource::memory::MemorySourceConfig;

    #[tokio::test]
    async fn keeps_each_row_once_at_its_best_distance() {
        let schema = Arc::new(Schema::new(vec![
            Field::new(DIST_COL, DataType::Float32, true),
            Field::new(ROW_ID, DataType::UInt64, true),
        ]));
        // Two input partitions, as from a per-partition ANN stream: row 7 is
        // in both, closer in the second.
        let batch = |dists: Vec<f32>, ids: Vec<u64>| {
            RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(Float32Array::from(dists)),
                    Arc::new(UInt64Array::from(ids)),
                ],
            )
            .unwrap()
        };
        let input = MemorySourceConfig::try_new_exec(
            &[
                vec![batch(vec![0.5, 0.9, 0.2], vec![7, 3, 1])],
                vec![batch(vec![0.1, 0.4], vec![7, 2])],
            ],
            schema.clone(),
            None,
        )
        .unwrap();
        let exec = AnnDedupExec::new(input, 3);
        let batches: Vec<RecordBatch> = exec
            .execute(0, Arc::new(TaskContext::default()))
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        let out = concat_batches(&schema, &batches).unwrap();
        let ids = out.column(1).as_primitive::<UInt64Type>().values().to_vec();
        let dists = out
            .column(0)
            .as_primitive::<Float32Type>()
            .values()
            .to_vec();
        assert_eq!(ids, vec![7, 1, 2]);
        assert_eq!(dists, vec![0.1, 0.2, 0.4]);
    }
}
