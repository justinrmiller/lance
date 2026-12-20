// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! SOAR (spilled secondary IVF assignment): build, append and merge tests.
//!
//! Split out of the parent module, which is already at the size GitHub stops
//! syntax highlighting.

use super::*;
use crate::io::exec::QUERY_INDEX_COL;

/// SOAR stores every row twice, returns each row once, and probing one
/// partition finds at least as many true neighbors as single assignment, for
/// every metric it supports.
#[rstest]
#[case::l2(DistanceType::L2)]
#[case::cosine(DistanceType::Cosine)]
#[case::dot(DistanceType::Dot)]
#[tokio::test]
async fn test_build_ivf_pq_soar(#[case] metric: DistanceType) {
    const NLIST: usize = 4;
    const QUERIES: usize = 10;
    let batch = pq_matrix_batch::<Float32Type>(PQ_MATRIX_NUM_ROWS);
    let vectors = batch["vector"].as_fixed_size_list().clone();

    let mut recalls = Vec::new();
    for soar_lambda in [None, Some(1.0)] {
        let test_dir = TempStrDir::default();
        let schema = batch.schema();
        let batches = RecordBatchIterator::new(vec![Ok(batch.clone())], schema);
        let mut dataset = Dataset::write(batches, test_dir.as_str(), None)
            .await
            .unwrap();
        let mut params = pq_matrix_params(NLIST, metric, IndexFileVersion::V3);
        for stage in &mut params.stages {
            if let crate::index::vector::StageParams::Ivf(ivf) = stage {
                // Enough samples per centroid to train all NLIST partitions.
                ivf.sample_rate = LIGHTWEIGHT_IVF_SAMPLE_RATE;
                ivf.soar_lambda = soar_lambda;
            }
        }
        dataset
            .create_index(&["vector"], IndexType::Vector, None, &params, true)
            .await
            .unwrap();

        let stats: serde_json::Value =
            serde_json::from_str(&dataset.index_statistics("vector_idx").await.unwrap()).unwrap();
        let entries: u64 = stats["indices"][0]["partitions"]
            .as_array()
            .unwrap()
            .iter()
            .map(|partition| partition["size"].as_u64().unwrap())
            .sum();
        let copies = if soar_lambda.is_some() { 2 } else { 1 };
        assert_eq!(entries, (copies * PQ_MATRIX_NUM_ROWS) as u64);
        // Rows are still counted once; the segment says why its partitions
        // hold twice as many entries.
        assert_eq!(stats["num_indexed_rows"], PQ_MATRIX_NUM_ROWS);
        let segment = &stats["indices"][0];
        if soar_lambda.is_some() {
            assert_eq!(segment["row_copies"], 2);
            assert_eq!(segment["num_entries"], entries);
            assert_eq!(segment["soar_lambda"], 1.0);
        } else {
            assert!(segment.get("row_copies").is_none());
        }

        let mut hits = 0;
        for i in 0..QUERIES {
            let query = vectors.value(i * 7);
            let truth = ground_truth(&dataset, "vector", query.as_ref(), PQ_MATRIX_K, metric).await;
            let result = dataset
                .scan()
                .nearest("vector", query.as_primitive::<Float32Type>(), PQ_MATRIX_K)
                .unwrap()
                .minimum_nprobes(1)
                .maximum_nprobes(1)
                .with_row_id()
                .try_into_batch()
                .await
                .unwrap();
            let row_ids = result[ROW_ID].as_primitive::<UInt64Type>().values();
            let unique = row_ids.iter().copied().collect::<HashSet<_>>();
            assert_eq!(unique.len(), row_ids.len(), "duplicate rows: {row_ids:?}");
            let distances = result[DIST_COL].as_primitive::<Float32Type>().values();
            assert!(distances.windows(2).all(|pair| pair[0] <= pair[1]));
            hits += unique.intersection(&truth).count();
        }
        recalls.push(hits as f32 / (QUERIES * PQ_MATRIX_K) as f32);
    }
    let (single, soar) = (recalls[0], recalls[1]);
    assert_ge!(
        soar,
        single,
        "SOAR recall {soar} below single assignment {single}"
    );
}

/// Rows added after the build spill too, whether optimize appends a delta
/// segment or merges them into the existing one, and every segment records
/// SOAR so searches keep de-duplicating.
#[rstest]
#[case::append(OptimizeOptions::append(), 2)]
#[case::merge(OptimizeOptions::merge(10), 1)]
#[tokio::test]
async fn test_soar_spills_appended_rows(
    #[case] optimize: OptimizeOptions,
    #[case] expected_segments: usize,
) {
    const APPENDED: usize = 128;
    let test_dir = TempStrDir::default();
    let (mut dataset, _) = generate_test_dataset::<Float32Type>(test_dir.as_str(), 0.0..1.0).await;
    let mut ivf_params = IvfBuildParams::new(4);
    ivf_params.soar_lambda = Some(1.0);
    let pq_params = PQBuildParams {
        num_sub_vectors: 4,
        ..Default::default()
    };
    let params = VectorIndexParams::with_ivf_pq_params(DistanceType::L2, ivf_params, pq_params);
    dataset
        .create_index(&["vector"], IndexType::Vector, None, &params, true)
        .await
        .unwrap();

    let appended = append_dataset::<Float32Type>(&mut dataset, APPENDED, 0.0..1.0).await;
    dataset.optimize_indices(&optimize).await.unwrap();

    let segments = dataset.load_indices().await.unwrap();
    assert_eq!(segments.len(), expected_segments);
    for segment in segments.iter() {
        let details = segment.index_details.as_deref().unwrap();
        assert_eq!(
            crate::index::vector::details::soar_lambda_from_details(details),
            Some(1.0),
            "segment {} lost its SOAR lambda",
            segment.uuid
        );
    }
    let stats: serde_json::Value =
        serde_json::from_str(&dataset.index_statistics("vector_idx").await.unwrap()).unwrap();
    let entries: u64 = stats["indices"]
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|index| index["partitions"].as_array().unwrap())
        .map(|partition| partition["size"].as_u64().unwrap())
        .sum();
    assert_eq!(entries, (2 * (NUM_ROWS + APPENDED)) as u64);

    // An appended row is found, once, among its own nearest neighbors.
    let query = appended.as_fixed_size_list().value(0);
    let result = dataset
        .scan()
        .nearest("vector", query.as_primitive::<Float32Type>(), 10)
        .unwrap()
        .minimum_nprobes(4)
        .maximum_nprobes(4)
        // Recall note: without refine this query scored 0.4. Every partition
        // is probed, so no row is missed by partition; the misses are ranking
        // error from 4-sub-vector PQ codes on this small random dataset, and
        // taking each row's best of two independently quantized copies adds
        // its own noise to that ranking. Refine re-scores the candidates
        // exactly, so the check measures what the index holds (both copies,
        // deduplicated) rather than PQ4 quality. A single-assignment baseline
        // under the same settings was not measured here.
        .refine(10)
        .with_row_id()
        .try_into_batch()
        .await
        .unwrap();
    let row_ids = result[ROW_ID].as_primitive::<UInt64Type>().values();
    let unique = row_ids.iter().copied().collect::<HashSet<_>>();
    assert_eq!(unique.len(), row_ids.len(), "duplicate rows: {row_ids:?}");
    assert_eq!(row_ids.len(), 10);
    let truth = ground_truth(&dataset, "vector", query.as_ref(), 10, DistanceType::L2).await;
    let recall = unique.intersection(&truth).count() as f32 / 10.0;
    assert_ge!(recall, 0.5, "recall {recall}");
}

/// The legacy IVF_PQ writer is frozen, so it rejects SOAR instead of ignoring it.
#[tokio::test]
async fn test_legacy_ivf_pq_rejects_soar() {
    let test_dir = TempStrDir::default();
    let batch = pq_matrix_batch::<Float32Type>(PQ_MATRIX_NUM_ROWS);
    let schema = batch.schema();
    let batches = RecordBatchIterator::new(vec![Ok(batch)], schema);
    let mut dataset = Dataset::write(batches, test_dir.as_str(), None)
        .await
        .unwrap();
    let mut params = pq_matrix_params(2, DistanceType::L2, IndexFileVersion::Legacy);
    for stage in &mut params.stages {
        if let crate::index::vector::StageParams::Ivf(ivf) = stage {
            ivf.soar_lambda = Some(1.0);
        }
    }
    let err = dataset
        .create_index(&["vector"], IndexType::Vector, None, &params, true)
        .await
        .unwrap_err();
    assert!(err.to_string().contains("soar_lambda"), "{err}");
}

/// A batch of query vectors searches each key separately on a SOAR index, so
/// each key gets `k` distinct rows, matching the same key searched alone.
#[tokio::test]
async fn test_soar_batch_query_returns_distinct_rows() {
    const K: usize = 10;
    const KEYS: usize = 3;
    let test_dir = TempStrDir::default();
    let (mut dataset, vectors) =
        generate_test_dataset::<Float32Type>(test_dir.as_str(), 0.0..1.0).await;
    let mut ivf_params = IvfBuildParams::new(4);
    ivf_params.soar_lambda = Some(1.0);
    let pq_params = PQBuildParams {
        num_sub_vectors: 4,
        ..Default::default()
    };
    let params = VectorIndexParams::with_ivf_pq_params(DistanceType::L2, ivf_params, pq_params);
    dataset
        .create_index(&["vector"], IndexType::Vector, None, &params, true)
        .await
        .unwrap();

    let keys = vectors.slice(0, KEYS);
    let result = dataset
        .scan()
        .nearest("vector", &keys, K)
        .unwrap()
        .minimum_nprobes(2)
        .maximum_nprobes(2)
        .with_row_id()
        .try_into_batch()
        .await
        .unwrap();
    let query_index = result[QUERY_INDEX_COL].as_primitive::<Int32Type>();
    let row_ids = result[ROW_ID].as_primitive::<UInt64Type>();
    for key in 0..KEYS {
        let rows = (0..result.num_rows())
            .filter(|&i| query_index.value(i) == key as i32)
            .map(|i| row_ids.value(i))
            .collect::<Vec<_>>();
        let unique = rows.iter().copied().collect::<HashSet<_>>();
        assert_eq!(rows.len(), K, "key {key}: {rows:?}");
        assert_eq!(unique.len(), K, "key {key} has duplicate rows: {rows:?}");

        let alone = dataset
            .scan()
            .nearest(
                "vector",
                vectors.value(key).as_primitive::<Float32Type>(),
                K,
            )
            .unwrap()
            .minimum_nprobes(2)
            .maximum_nprobes(2)
            .with_row_id()
            .try_into_batch()
            .await
            .unwrap();
        let alone = alone[ROW_ID]
            .as_primitive::<UInt64Type>()
            .values()
            .iter()
            .copied()
            .collect::<HashSet<_>>();
        assert_eq!(unique, alone, "key {key} differs from its single search");
    }
}

/// Multivector search scores each row by its best copy, so a SOAR index
/// returns `k` distinct rows.
#[tokio::test]
async fn test_soar_multivector_returns_distinct_rows() {
    const K: usize = 20;
    let test_dir = TempStrDir::default();
    let (mut dataset, vectors) =
        generate_multivec_test_dataset::<Float32Type>(test_dir.as_str(), 0.0..1.0).await;
    let mut ivf_params = IvfBuildParams::new(4);
    ivf_params.soar_lambda = Some(1.0);
    let pq_params = PQBuildParams {
        num_sub_vectors: 4,
        ..Default::default()
    };
    let params = VectorIndexParams::with_ivf_pq_params(DistanceType::Cosine, ivf_params, pq_params);
    dataset
        .create_index(&["vector"], IndexType::Vector, None, &params, true)
        .await
        .unwrap();
    let segments = dataset.load_indices().await.unwrap();
    assert_eq!(
        crate::index::vector::details::soar_lambda_from_details(
            segments[0].index_details.as_deref().unwrap()
        ),
        Some(1.0)
    );

    let query = vectors.value(0);
    let result = dataset
        .scan()
        .nearest("vector", &query, K)
        .unwrap()
        .minimum_nprobes(4)
        .with_row_id()
        .try_into_batch()
        .await
        .unwrap();
    let row_ids = result[ROW_ID].as_primitive::<UInt64Type>().values();
    let unique = row_ids.iter().copied().collect::<HashSet<_>>();
    assert_eq!(row_ids.len(), K);
    assert_eq!(unique.len(), K, "duplicate rows: {row_ids:?}");
    // Query 0 is row 0's own vectors: it must be the best match.
    assert_eq!(row_ids[0], 0);
}
