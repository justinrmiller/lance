"""Load an ann-benchmarks HDF5 file into a Lance dataset and build vector indices.

The dataset keeps an ``id`` column equal to the row's position in the HDF5
``train`` array so ground-truth neighbor ids can be compared directly.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import h5py
import lance
import numpy as np
import pyarrow as pa


def to_table(vectors: np.ndarray) -> pa.Table:
    """Wrap a 2-D float32 array as an ``(id, vector)`` Arrow table."""
    dim = vectors.shape[1]
    flat = pa.array(vectors.astype(np.float32).ravel(), type=pa.float32())
    vector_col = pa.FixedSizeListArray.from_arrays(flat, dim)
    ids = pa.array(np.arange(len(vectors), dtype=np.int64))
    return pa.table({"id": ids, "vector": vector_col})


def main() -> None:
    """Write the dataset and build each requested index type."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("hdf5", type=Path)
    parser.add_argument("out", type=Path, help="Directory that receives one dataset per index")
    parser.add_argument("--partitions", type=int, default=1024)
    parser.add_argument("--sub-vectors", type=int, default=16)
    parser.add_argument("--metric", default="l2")
    parser.add_argument(
        "--index-types", nargs="+", default=["IVF_PQ"], help="e.g. IVF_PQ IVF_HNSW_SQ IVF_RQ"
    )
    args = parser.parse_args()

    with h5py.File(args.hdf5, "r") as f:
        train = np.asarray(f["train"], dtype=np.float32)
    table = to_table(train)

    for index_type in args.index_types:
        uri = args.out / f"{index_type.lower()}.lance"
        if uri.exists():
            print(f"{uri} exists, skipping")
            continue
        ds = lance.write_dataset(table, uri, max_rows_per_file=250_000)
        sub_vectors = args.sub_vectors if index_type.endswith("PQ") else None
        start = time.perf_counter()
        ds.create_index(
            "vector",
            index_type=index_type,
            num_partitions=args.partitions,
            num_sub_vectors=sub_vectors,
            metric=args.metric,
        )
        print(f"{index_type}: built in {time.perf_counter() - start:.1f}s -> {uri}")


if __name__ == "__main__":
    main()
