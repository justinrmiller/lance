// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Transform of a Vector Input with partition IDs.

use std::ops::Range;
use std::sync::Arc;

use arrow_array::Float32Array;
use arrow_array::{
    Array, FixedSizeListArray, RecordBatch, UInt32Array, cast::AsArray, types::UInt32Type,
};
use lance_table::utils::LanceIteratorExtension;
use tracing::instrument;

use lance_arrow::RecordBatchExt;
use lance_core::Result;
use lance_linalg::distance::DistanceType;
use lance_linalg::distance::dot::{dot, dot_distance};
use lance_linalg::distance::l2::{F32L2Kernel, l2};

use crate::vector::kmeans::compute_partitions_arrow_array_with_l2;
use crate::vector::transform::Transformer;
use crate::vector::utils::SimpleIndex;
use crate::vector::{CENTROID_DIST_COLUMN, CENTROID_DIST_FIELD, LOSS_METADATA_KEY, PART_ID_FIELD};

use super::PART_ID_COLUMN;

/// PartitionTransformer
///
/// It computes the partition ID for each row from the input batch,
/// and adds the partition ID as a new column to the batch,
/// and adds the loss as a metadata to the batch.
///
/// If the partition ID ("__ivf_part_id") column is already present in the Batch,
/// this transform is a Noop.
///
#[derive(Debug)]
pub struct PartitionTransformer {
    centroids: FixedSizeListArray,
    distance_type: DistanceType,
    input_column: String,
    output_column: String,
    with_distance: bool,
    index: Option<SimpleIndex>,
    f32_l2: F32L2Kernel,
}

impl PartitionTransformer {
    pub fn new(
        centroids: FixedSizeListArray,
        distance_type: DistanceType,
        input_column: impl AsRef<str>,
    ) -> Self {
        Self::new_with_l2(
            centroids,
            distance_type,
            input_column,
            F32L2Kernel::Standard,
        )
    }

    pub(super) fn new_with_l2(
        centroids: FixedSizeListArray,
        distance_type: DistanceType,
        input_column: impl AsRef<str>,
        f32_l2: F32L2Kernel,
    ) -> Self {
        let index = SimpleIndex::may_train_index_with_l2(
            centroids.values().clone(),
            centroids.value_length() as usize,
            distance_type,
            f32_l2,
        )
        .unwrap();

        Self {
            centroids,
            distance_type,
            input_column: input_column.as_ref().to_owned(),
            output_column: PART_ID_COLUMN.to_owned(),
            with_distance: false,
            index,
            f32_l2,
        }
    }

    pub fn with_distance(mut self, with_distance: bool) -> Self {
        self.with_distance = with_distance;
        self
    }

    fn with_distances_to_chosen_partitions(&self, batch: &RecordBatch) -> Result<RecordBatch> {
        let fsl = self.input_vectors(batch)?;
        let part_ids = batch
            .column_by_name(&self.output_column)
            .expect("checked by the caller")
            .as_primitive::<UInt32Type>();
        let num_centroids = self.centroids.len();
        let mut dists = Vec::with_capacity(fsl.len());
        for (vector, part_id) in fsl.iter().zip(part_ids.iter()) {
            let (Some(vector), Some(part_id)) = (vector, part_id) else {
                dists.push(None);
                continue;
            };
            // The ids can come from the caller (a precomputed partitions file
            // or shuffle buffers), so they are checked before indexing.
            if part_id as usize >= num_centroids {
                return Err(lance_core::Error::invalid_input(format!(
                    "partition id {part_id} is out of range for {num_centroids} centroids"
                )));
            }
            let centroid = self.centroids.slice(part_id as usize, 1);
            let dist = self.distance_type.batch(vector.as_ref(), &centroid)?;
            dists.push(Some(dist.value(0)));
        }
        let loss = dists
            .iter()
            .map(|d| d.unwrap_or_default() as f64)
            .sum::<f64>();
        let batch = batch.drop_column(CENTROID_DIST_COLUMN)?.try_with_column(
            CENTROID_DIST_FIELD.clone(),
            Arc::new(Float32Array::from(dists)),
        )?;
        Ok(batch.add_metadata(LOSS_METADATA_KEY.to_owned(), loss.to_string())?)
    }

    fn input_vectors<'a>(&self, batch: &'a RecordBatch) -> Result<&'a FixedSizeListArray> {
        let arr = batch.column_by_name(&self.input_column).ok_or_else(|| {
            lance_core::Error::index(format!(
                "PartitionTransformer: column {} not found in the RecordBatch",
                self.input_column
            ))
        })?;
        arr.as_fixed_size_list_opt().ok_or_else(|| {
            lance_core::Error::index(format!(
                "PartitionTransformer: column {} is not a FixedSizeListArray: {}",
                self.input_column,
                arr.data_type(),
            ))
        })
    }
}
impl Transformer for PartitionTransformer {
    #[instrument(name = "PartitionTransformer::transform", level = "debug", skip_all)]
    fn transform(&self, batch: &RecordBatch) -> Result<RecordBatch> {
        let has_part_ids = batch.column_by_name(&self.output_column).is_some();
        let needs_dists =
            self.with_distance && batch.column_by_name(CENTROID_DIST_COLUMN).is_none();
        if has_part_ids && !needs_dists {
            // If the output columns are already present, we don't need to compute it again.
            return Ok(batch.clone());
        }
        if has_part_ids {
            // The caller chose every row's partition (a join placing rows where
            // there is room): keep it and measure the distance to that centroid
            // rather than reassign the row to its nearest one.
            return self.with_distances_to_chosen_partitions(batch);
        }

        // clear the columns if any of them is present
        let batch = batch
            .drop_column(PART_ID_COLUMN)?
            .drop_column(CENTROID_DIST_COLUMN)?;
        let fsl = self.input_vectors(&batch)?;

        let (part_ids, dists) = match &self.index {
            Some(index) => {
                // One visited set for the batch: the HNSW's shared pool, taken
                // from and returned to on every search, is contended by every
                // thread transforming a batch.
                let mut visited = index.visited_generator();
                fsl.iter()
                    .map(|vec| match vec {
                        Some(v) => {
                            let (id, dist) = index.search(v, &mut visited)?;
                            Ok((Some(id), Some(dist)))
                        }
                        None => Ok((None, None)),
                    })
                    .collect::<Result<Vec<_>>>()?
                    .into_iter()
                    .unzip()
            }
            None => compute_partitions_arrow_array_with_l2(
                &self.centroids,
                fsl,
                self.distance_type,
                self.f32_l2,
            )?,
        };
        let loss = dists
            .iter()
            .map(|d| d.unwrap_or_default() as f64)
            .sum::<f64>();
        let part_ids = UInt32Array::from(part_ids);
        let mut batch = batch.try_with_column(PART_ID_FIELD.clone(), Arc::new(part_ids))?;
        if self.with_distance {
            let dists = Float32Array::from(dists);
            batch = batch.try_with_column(CENTROID_DIST_FIELD.clone(), Arc::new(dists))?;
        }
        Ok(batch.add_metadata(LOSS_METADATA_KEY.to_owned(), loss.to_string())?)
    }
}

/// Appends a second copy of every row, assigned to its SOAR secondary partition.
///
/// SOAR (Sun et al., "SOAR: Improved Indexing for Approximate Nearest Neighbor
/// Search", NeurIPS 2023) picks the secondary centroid `c'` minimizing
/// `||x - c'||^2 + lambda * <r, x - c'>^2 / ||r||^2`, where `r = x - c` is the
/// residual to the primary centroid. The second term penalizes a secondary
/// residual parallel to the primary one, because a query that the primary
/// partition misses is most likely to lie along `r`: plain nearest-two spilling
/// duplicates rows into partitions that miss the same queries.
///
/// The rule is stated in residuals, so it holds for any primary assignment:
/// the paper derives it for inner-product search, and it serves L2 (and
/// cosine, normalized to L2) the same way. Only the stored centroid distance
/// follows the metric.
///
/// It must run right after [`PartitionTransformer`], before any transform that
/// reads the partition column (residuals, partition filters), so the copy is
/// encoded against its own centroid.
#[derive(Debug)]
pub struct SoarSpillTransformer {
    centroids: FixedSizeListArray,
    vector_column: String,
    lambda: f32,
    distance_type: DistanceType,
}

impl SoarSpillTransformer {
    /// `centroids` must be in the same (already normalized, for cosine) space
    /// as the vectors. `distance_type` is the metric partitions are assigned
    /// with, L2 or dot; it decides the copy's stored centroid distance.
    pub fn try_new(
        centroids: FixedSizeListArray,
        vector_column: impl AsRef<str>,
        lambda: f32,
        distance_type: DistanceType,
    ) -> Result<Self> {
        if !matches!(distance_type, DistanceType::L2 | DistanceType::Dot) {
            return Err(lance_core::Error::not_supported(format!(
                "SOAR spilling supports the L2, cosine and dot metrics, got {distance_type}"
            )));
        }
        if !lambda.is_finite() || lambda < 0.0 {
            return Err(lance_core::Error::invalid_input(format!(
                "soar_lambda must be finite and non-negative, got {lambda}"
            )));
        }
        if centroids.len() < 2 {
            return Err(lance_core::Error::invalid_input(format!(
                "SOAR spilling needs at least 2 partitions, got {}",
                centroids.len()
            )));
        }
        if centroids.value_type() != arrow_schema::DataType::Float32 {
            return Err(lance_core::Error::not_supported(format!(
                "SOAR spilling supports float32 centroids only, got {}",
                centroids.value_type()
            )));
        }
        Ok(Self {
            centroids,
            vector_column: vector_column.as_ref().to_owned(),
            lambda,
            distance_type,
        })
    }

    /// The SOAR secondary partition of `vector`, whose primary is `primary`,
    /// and the copy's distance to that centroid in the assignment metric.
    fn secondary(&self, vector: &[f32], primary: usize, centroids: &[f32]) -> (u32, f32) {
        let dim = vector.len();
        let residual: Vec<f32> = vector
            .iter()
            .zip(&centroids[primary * dim..(primary + 1) * dim])
            .map(|(x, c)| x - c)
            .collect();
        let residual_norm = dot(&residual, &residual);
        let residual_dot_x = dot(&residual, vector);
        let mut best = (u32::MAX, f32::INFINITY, f32::INFINITY);
        for (part_id, centroid) in centroids.chunks_exact(dim).enumerate() {
            if part_id == primary {
                continue;
            }
            let dist = l2(vector, centroid);
            // A vector sitting on its centroid has no direction to avoid.
            let parallel = if residual_norm > f32::EPSILON {
                let r_dot_offset = residual_dot_x - dot(&residual, centroid);
                r_dot_offset * r_dot_offset / residual_norm
            } else {
                0.0
            };
            let loss = dist + self.lambda * parallel;
            if loss < best.1 {
                best = (part_id as u32, loss, dist);
            }
        }
        let dist = match self.distance_type {
            DistanceType::Dot => {
                let part = best.0 as usize;
                dot_distance(vector, &centroids[part * dim..(part + 1) * dim])
            }
            _ => best.2,
        };
        (best.0, dist)
    }
}

impl Transformer for SoarSpillTransformer {
    #[instrument(name = "SoarSpillTransformer::transform", level = "debug", skip_all)]
    fn transform(&self, batch: &RecordBatch) -> Result<RecordBatch> {
        let vectors = batch
            .column_by_name(&self.vector_column)
            .and_then(|arr| arr.as_fixed_size_list_opt())
            .ok_or_else(|| {
                lance_core::Error::index(format!(
                    "SoarSpillTransformer: column {} is missing or not a FixedSizeList",
                    self.vector_column
                ))
            })?;
        let values = vectors
            .values()
            .as_primitive_opt::<arrow_array::types::Float32Type>()
            .ok_or_else(|| {
                lance_core::Error::not_supported(format!(
                    "SOAR spilling supports float32 vectors only, got {}",
                    vectors.value_type()
                ))
            })?;
        let primaries = batch
            .column_by_name(PART_ID_COLUMN)
            .ok_or_else(|| {
                lance_core::Error::index(
                    "SoarSpillTransformer must run after partition assignment".to_string(),
                )
            })?
            .as_primitive::<UInt32Type>();
        let centroids = self
            .centroids
            .values()
            .as_primitive::<arrow_array::types::Float32Type>()
            .values();
        let dim = vectors.value_length() as usize;
        let values = &values.values()[vectors.offset() * dim..];

        let (secondaries, dists): (Vec<Option<u32>>, Vec<Option<f32>>) = primaries
            .iter()
            .enumerate()
            .map(|(row, primary)| match primary {
                Some(primary) if vectors.is_valid(row) => {
                    let vector = &values[row * dim..(row + 1) * dim];
                    let (part_id, dist) = self.secondary(vector, primary as usize, centroids);
                    (Some(part_id), Some(dist))
                }
                _ => (None, None),
            })
            .unzip();

        let mut spilled = batch.drop_column(PART_ID_COLUMN)?.try_with_column(
            PART_ID_FIELD.clone(),
            Arc::new(UInt32Array::from(secondaries)),
        )?;
        if batch.column_by_name(CENTROID_DIST_COLUMN).is_some() {
            spilled = spilled.drop_column(CENTROID_DIST_COLUMN)?.try_with_column(
                CENTROID_DIST_FIELD.clone(),
                Arc::new(Float32Array::from(dists)),
            )?;
        }
        // Keep the input's column order so the two halves concatenate.
        let spilled = spilled.project_by_schema(batch.schema().as_ref())?;
        Ok(arrow_select::concat::concat_batches(
            &batch.schema(),
            [batch, &spilled],
        )?)
    }
}

#[derive(Debug)]
pub(super) struct PartitionFilter {
    /// The partition column name.
    column: String,
    /// The partition range to filter.
    partition_range: Range<u32>,
}

impl PartitionFilter {
    pub fn new(column: impl AsRef<str>, partition_range: Range<u32>) -> Self {
        Self {
            column: column.as_ref().to_owned(),
            partition_range,
        }
    }

    fn filter_row_ids(&self, partition_ids: &[u32]) -> Vec<u32> {
        partition_ids
            .iter()
            .enumerate()
            .filter_map(|(idx, &part_id)| {
                if self.partition_range.contains(&part_id) {
                    Some(idx as u32)
                } else {
                    None
                }
            })
            // in most cases, no partition will be filtered out.
            .exact_size(partition_ids.len())
            .collect()
    }
}

impl Transformer for PartitionFilter {
    #[instrument(name = "PartitionFilter::transform", level = "debug", skip_all)]
    fn transform(&self, batch: &RecordBatch) -> Result<RecordBatch> {
        // TODO: use datafusion execute?
        let arr = batch.column_by_name(&self.column).ok_or_else(|| {
            lance_core::Error::index(format!(
                "PartitionFilter: column {} not found in the RecordBatch",
                self.column
            ))
        })?;
        let part_ids = arr.as_primitive::<UInt32Type>();
        let indices = UInt32Array::from(self.filter_row_ids(part_ids.values()));
        Ok(batch.take(&indices)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use arrow_array::{ArrayRef, Int32Array, cast::AsArray, types::Float32Type};
    use arrow_schema::{DataType, Field, Schema};
    use lance_arrow::FixedSizeListArrayExt;

    const VECTOR_COLUMN: &str = "v";

    /// x = (0.5, 0) belongs to c0 = (0, 0). c1 = (1.2, 0) is the second
    /// nearest centroid, but it lies along the residual r = (0.5, 0): a query
    /// c0 misses in that direction is also likely missed by c1. SOAR's
    /// orthogonality term picks c2 = (0.5, 0.8) instead; with lambda = 0 it
    /// degenerates to nearest-2 spilling.
    #[rstest::rstest]
    #[case::soar(1.0, 2)]
    #[case::nearest_two(0.0, 1)]
    fn soar_spill_picks_an_orthogonal_secondary(#[case] lambda: f32, #[case] secondary: u32) {
        let centroids = FixedSizeListArray::try_new_from_values(
            Float32Array::from(vec![0.0, 0.0, 1.2, 0.0, 0.5, 0.8]),
            2,
        )
        .unwrap();
        let vectors =
            FixedSizeListArray::try_new_from_values(Float32Array::from(vec![0.5f32, 0.0]), 2)
                .unwrap();
        let batch =
            RecordBatch::try_from_iter([(VECTOR_COLUMN, Arc::new(vectors) as ArrayRef)]).unwrap();
        let assigned =
            PartitionTransformer::new(centroids.clone(), DistanceType::L2, VECTOR_COLUMN)
                .with_distance(true)
                .transform(&batch)
                .unwrap();
        let spilled =
            SoarSpillTransformer::try_new(centroids, VECTOR_COLUMN, lambda, DistanceType::L2)
                .unwrap()
                .transform(&assigned)
                .unwrap();

        assert_eq!(spilled.num_rows(), 2);
        assert_eq!(spilled.schema(), assigned.schema());
        let part_ids = spilled[PART_ID_COLUMN].as_primitive::<UInt32Type>();
        assert_eq!(part_ids.values().to_vec(), vec![0, secondary]);
        // The copy carries its distance to its own centroid, for RQ's encoding.
        let dists = spilled[CENTROID_DIST_COLUMN].as_primitive::<Float32Type>();
        let expected = if secondary == 2 { 0.64 } else { 0.49 };
        assert!(
            (dists.value(1) - expected).abs() < 1e-5,
            "{}",
            dists.value(1)
        );
    }

    #[test]
    fn soar_spill_rejects_invalid_lambda() {
        let centroids =
            FixedSizeListArray::try_new_from_values(Float32Array::from(vec![0.0, 1.0]), 1).unwrap();
        for lambda in [-1.0, f32::NAN, f32::INFINITY] {
            assert!(
                SoarSpillTransformer::try_new(
                    centroids.clone(),
                    VECTOR_COLUMN,
                    lambda,
                    DistanceType::L2
                )
                .is_err()
            );
        }
        assert!(
            SoarSpillTransformer::try_new(centroids, VECTOR_COLUMN, 1.0, DistanceType::Hamming)
                .is_err()
        );
    }

    /// Under dot product the copy goes to another partition and stores its
    /// dot distance, `1 - <x, c'>`, the metric RQ's dot encoding expects.
    #[test]
    fn soar_spill_stores_dot_distance() {
        let centroids = FixedSizeListArray::try_new_from_values(
            Float32Array::from(vec![1.0, 0.0, 0.0, 1.0, -1.0, 0.0]),
            2,
        )
        .unwrap();
        let x = [0.9f32, 0.3];
        let vectors =
            FixedSizeListArray::try_new_from_values(Float32Array::from(x.to_vec()), 2).unwrap();
        let batch =
            RecordBatch::try_from_iter([(VECTOR_COLUMN, Arc::new(vectors) as ArrayRef)]).unwrap();
        let assigned =
            PartitionTransformer::new(centroids.clone(), DistanceType::Dot, VECTOR_COLUMN)
                .with_distance(true)
                .transform(&batch)
                .unwrap();
        let spilled =
            SoarSpillTransformer::try_new(centroids.clone(), VECTOR_COLUMN, 1.0, DistanceType::Dot)
                .unwrap()
                .transform(&assigned)
                .unwrap();

        let part_ids = spilled[PART_ID_COLUMN].as_primitive::<UInt32Type>();
        assert_eq!(part_ids.value(0), 0, "x is nearest c0 by dot product");
        let secondary = part_ids.value(1) as usize;
        assert_ne!(secondary, 0);
        let values = centroids.values().as_primitive::<Float32Type>().values();
        let expected = 1.0 - dot(&x, &values[secondary * 2..secondary * 2 + 2]);
        let dists = spilled[CENTROID_DIST_COLUMN].as_primitive::<Float32Type>();
        assert!(
            (dists.value(1) - expected).abs() < 1e-6,
            "{}",
            dists.value(1)
        );
    }

    #[test]
    fn hnsw_build_assignment_uses_its_pair_reduction() {
        let mut centroid = [1.0; 128];
        centroid[0] = 4096.0;
        let query = [0.0; 128];
        let centroids =
            FixedSizeListArray::try_new_from_values(Float32Array::from(centroid.to_vec()), 128)
                .unwrap();
        let vectors =
            FixedSizeListArray::try_new_from_values(Float32Array::from(query.to_vec()), 128)
                .unwrap();
        let batch =
            RecordBatch::try_from_iter([(VECTOR_COLUMN, Arc::new(vectors) as ArrayRef)]).unwrap();
        for kernel in [F32L2Kernel::FourAccumulators, F32L2Kernel::Standard] {
            let transform = PartitionTransformer::new_with_l2(
                centroids.clone(),
                DistanceType::L2,
                VECTOR_COLUMN,
                kernel,
            )
            .with_distance(true);
            let result = transform.transform(&batch).unwrap();
            let distances = result
                .column_by_name(CENTROID_DIST_COLUMN)
                .unwrap()
                .as_primitive::<Float32Type>();
            assert_eq!(
                distances.value(0).to_bits(),
                kernel.pair()(&centroid, &query).to_bits()
            );
        }
    }

    /// Two centroids far enough apart that assignment is unambiguous regardless
    /// of accumulation precision.
    fn centroids() -> FixedSizeListArray {
        FixedSizeListArray::try_new_from_values(Float32Array::from(vec![0.0, 0.0, 100.0, 100.0]), 2)
            .unwrap()
    }

    fn transformer() -> PartitionTransformer {
        PartitionTransformer::new(centroids(), DistanceType::L2, VECTOR_COLUMN)
    }

    fn vector_batch(vectors: Vec<Vec<f32>>) -> RecordBatch {
        let fsl = FixedSizeListArray::from_iter_primitive::<arrow_array::types::Float32Type, _, _>(
            vectors.into_iter().map(|v| Some(v.into_iter().map(Some))),
            2,
        );
        let schema = Schema::new(vec![Field::new(
            VECTOR_COLUMN,
            fsl.data_type().clone(),
            true,
        )]);
        RecordBatch::try_new(schema.into(), vec![Arc::new(fsl)]).unwrap()
    }

    fn part_ids_of(batch: &RecordBatch) -> Vec<Option<u32>> {
        batch
            .column_by_name(PART_ID_COLUMN)
            .unwrap()
            .as_primitive::<UInt32Type>()
            .iter()
            .collect()
    }

    fn loss_of(batch: &RecordBatch) -> f64 {
        batch
            .schema_ref()
            .metadata()
            .get(LOSS_METADATA_KEY)
            .expect("loss metadata should be attached")
            .parse()
            .unwrap()
    }

    /// A vector assigned to the wrong partition is never searched in the right
    /// one, so this is the assertion the whole file exists for.
    #[test]
    fn test_assigns_the_nearest_centroid() {
        let batch = vector_batch(vec![vec![1.0, -1.0], vec![99.0, 101.0], vec![2.0, 2.0]]);

        let output = transformer().transform(&batch).unwrap();

        assert_eq!(part_ids_of(&output), vec![Some(0), Some(1), Some(0)]);
        // The vector column survives untouched next to the new partition column.
        assert_eq!(
            output.column_by_name(VECTOR_COLUMN).unwrap(),
            batch.column_by_name(VECTOR_COLUMN).unwrap()
        );
    }

    /// Loss is the accumulated centroid distance and is read back by the
    /// shuffler, so it has to be attached even when nothing is off-centroid.
    #[test]
    fn test_loss_is_zero_when_vectors_sit_on_centroids() {
        let batch = vector_batch(vec![vec![0.0, 0.0], vec![100.0, 100.0]]);

        let output = transformer().transform(&batch).unwrap();

        assert_eq!(loss_of(&output), 0.0);
    }

    #[test]
    fn test_loss_accumulates_across_rows() {
        let batch = vector_batch(vec![vec![3.0, 4.0], vec![100.0, 100.0]]);

        let loss = loss_of(&transformer().transform(&batch).unwrap());

        assert!(
            loss > 0.0,
            "loss should reflect the off-centroid row: {loss}"
        );
    }

    #[test]
    fn test_centroid_distance_is_opt_in() {
        let batch = vector_batch(vec![vec![1.0, 1.0]]);

        let without = transformer().transform(&batch).unwrap();
        assert!(without.column_by_name(CENTROID_DIST_COLUMN).is_none());

        let with = transformer().with_distance(true).transform(&batch).unwrap();
        let dists = with
            .column_by_name(CENTROID_DIST_COLUMN)
            .expect("distance column requested")
            .as_primitive::<arrow_array::types::Float32Type>();
        assert_eq!(dists.len(), 1);
        assert!(dists.value(0) > 0.0);
    }

    /// Recomputing over an already-assigned batch would waste the work and could
    /// disagree with the ids the caller already wrote.
    #[test]
    fn test_keeps_chosen_partitions_and_measures_their_distance() {
        // A caller that chose partition 1 for a vector nearest to partition 0
        // gets the distance to partition 1, not a new assignment.
        let batch = vector_batch(vec![vec![1.0, 1.0]])
            .try_with_column(
                PART_ID_FIELD.clone(),
                Arc::new(UInt32Array::from(vec![1_u32])),
            )
            .unwrap();
        let output = transformer().with_distance(true).transform(&batch).unwrap();
        assert_eq!(part_ids_of(&output), vec![Some(1)]);
        let dists = output
            .column_by_name(CENTROID_DIST_COLUMN)
            .unwrap()
            .as_primitive::<arrow_array::types::Float32Type>();
        assert!((dists.value(0) - 99.0_f32 * 99.0 * 2.0).abs() < 1e-3);
        assert!((loss_of(&output) - 99.0_f64 * 99.0 * 2.0).abs() < 1e-3);
    }

    #[test]
    fn test_rejects_a_chosen_partition_beyond_the_centroids() {
        let batch = vector_batch(vec![vec![1.0, 1.0]])
            .try_with_column(
                PART_ID_FIELD.clone(),
                Arc::new(UInt32Array::from(vec![5_u32])),
            )
            .unwrap();
        let error = transformer()
            .with_distance(true)
            .transform(&batch)
            .unwrap_err();
        assert!(
            matches!(error, lance_core::Error::InvalidInput { .. }),
            "expected InvalidInput, got {error:?}"
        );
        assert!(
            error
                .to_string()
                .contains("partition id 5 is out of range for 2 centroids"),
            "{error}"
        );
    }

    #[test]
    fn test_is_noop_when_partitions_already_present() {
        let assigned = transformer()
            .transform(&vector_batch(vec![vec![1.0, 1.0]]))
            .unwrap();

        let output = transformer().transform(&assigned).unwrap();

        assert_eq!(output, assigned);
    }

    /// Partitions present but distances missing is the one case that still has to
    /// recompute, otherwise `with_distance` silently returns a batch without the
    /// column it promised.
    #[test]
    fn test_recomputes_when_distance_requested_but_absent() {
        let assigned = transformer()
            .transform(&vector_batch(vec![vec![1.0, 1.0]]))
            .unwrap();
        assert!(assigned.column_by_name(CENTROID_DIST_COLUMN).is_none());

        let output = transformer()
            .with_distance(true)
            .transform(&assigned)
            .unwrap();

        assert!(output.column_by_name(CENTROID_DIST_COLUMN).is_some());
        assert_eq!(part_ids_of(&output), vec![Some(0)]);
    }

    #[test]
    fn test_reports_missing_vector_column() {
        let batch = RecordBatch::try_new(
            Schema::new(vec![Field::new("other", DataType::Int32, false)]).into(),
            vec![Arc::new(Int32Array::from(vec![1]))],
        )
        .unwrap();

        let message = transformer().transform(&batch).unwrap_err().to_string();

        assert!(message.contains(VECTOR_COLUMN), "{message}");
        assert!(message.contains("not found"), "{message}");
    }

    #[test]
    fn test_reports_non_vector_column() {
        let batch = RecordBatch::try_new(
            Schema::new(vec![Field::new(VECTOR_COLUMN, DataType::Int32, false)]).into(),
            vec![Arc::new(Int32Array::from(vec![1]))],
        )
        .unwrap();

        let message = transformer().transform(&batch).unwrap_err().to_string();

        assert!(message.contains("is not a FixedSizeListArray"), "{message}");
        assert!(message.contains("Int32"), "{message}");
    }

    fn partitioned_batch(part_ids: Vec<u32>, tags: Vec<i32>) -> RecordBatch {
        let schema = Schema::new(vec![
            Field::new(PART_ID_COLUMN, DataType::UInt32, false),
            Field::new("tag", DataType::Int32, false),
        ]);
        RecordBatch::try_new(
            schema.into(),
            vec![
                Arc::new(UInt32Array::from(part_ids)),
                Arc::new(Int32Array::from(tags)),
            ],
        )
        .unwrap()
    }

    /// A sharded build only writes the partitions in its own range. Keeping a row
    /// outside the range would put it in the wrong shard's file; dropping one
    /// inside it loses the vector from the index entirely.
    #[test]
    fn test_partition_filter_keeps_only_the_requested_range() {
        let batch = partitioned_batch(vec![0, 3, 1, 7, 2], vec![10, 13, 11, 17, 12]);

        let output = PartitionFilter::new(PART_ID_COLUMN, 1..3)
            .transform(&batch)
            .unwrap();

        let kept: Vec<u32> = output
            .column_by_name(PART_ID_COLUMN)
            .unwrap()
            .as_primitive::<UInt32Type>()
            .values()
            .to_vec();
        assert_eq!(kept, vec![1, 2]);
        // The filter has to carry every other column along with it.
        let tags: Vec<i32> = output
            .column_by_name("tag")
            .unwrap()
            .as_primitive::<arrow_array::types::Int32Type>()
            .values()
            .to_vec();
        assert_eq!(tags, vec![11, 12]);
    }

    #[test]
    fn test_partition_filter_can_keep_nothing() {
        let batch = partitioned_batch(vec![0, 5], vec![1, 2]);

        let output = PartitionFilter::new(PART_ID_COLUMN, 9..10)
            .transform(&batch)
            .unwrap();

        assert_eq!(output.num_rows(), 0);
        assert_eq!(output.schema(), batch.schema());
    }

    #[test]
    fn test_partition_filter_reports_missing_column() {
        let batch = partitioned_batch(vec![0], vec![1]);

        let message = PartitionFilter::new("absent", 0..1)
            .transform(&batch)
            .unwrap_err()
            .to_string();

        assert!(message.contains("absent"), "{message}");
    }
}
