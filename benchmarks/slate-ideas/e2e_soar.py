"""End-to-end comparison of single vs SOAR IVF assignment in a Lance build.

Needs a pylance built from a branch with the experimental ``soar_lambda``
IVF build parameter. For each index and probe count it reports recall@k,
median latency and the I/O of each query as Lance's ``analyze_plan`` counts
it, with the index cache disabled so every query pays for its partition reads
(the cold-cache case that object storage cares about).
"""

from __future__ import annotations

import argparse
import re
import statistics
import time
from pathlib import Path
from typing import Any

import h5py
import lance
import numpy as np
import pyarrow as pa

METRIC_PATTERN = re.compile(r"\b(iops|requests|bytes_read)=(\d+)")


def build(
    table: pa.Table, uri: Path, partitions: int, sub_vectors: int, soar: float | None
) -> None:
    """Write the dataset at ``uri`` and build an IVF_PQ index, optionally with SOAR."""
    if uri.exists():
        return
    ds = lance.write_dataset(table, uri, max_rows_per_file=250_000)
    # `soar_lambda` is experimental and missing from the released type stubs.
    kwargs: dict[str, Any] = {} if soar is None else {"soar_lambda": soar}
    start = time.perf_counter()
    ds.create_index(
        "vector",
        index_type="IVF_PQ",
        num_partitions=partitions,
        num_sub_vectors=sub_vectors,
        **kwargs,
    )
    print(f"built {uri.name} in {time.perf_counter() - start:.1f}s")


def io_totals(plan: str) -> dict[str, int]:
    """Sum the I/O counters of every node in an ``analyze_plan`` rendering."""
    totals = {"iops": 0, "requests": 0, "bytes_read": 0}
    for name, value in METRIC_PATTERN.findall(plan):
        totals[name] += int(value)
    return totals


def evaluate(
    uri: Path,
    queries: np.ndarray,
    truth: np.ndarray,
    k: int,
    nprobes: int,
    refine: int | None,
    io_queries: int,
) -> dict[str, float]:
    """Recall, latency and per-query I/O for one index at one probe count."""
    ds = lance.dataset(uri, index_cache_size_bytes=0)
    hits = 0
    latencies = []
    for q, t in zip(queries, truth, strict=True):
        nearest = {"column": "vector", "q": q, "k": k, "nprobes": nprobes}
        if refine:
            nearest["refine_factor"] = refine
        start = time.perf_counter()
        table = ds.to_table(nearest=nearest, columns=["id"])
        latencies.append(time.perf_counter() - start)
        ids = table["id"].to_numpy()
        assert len(set(ids.tolist())) == len(ids), "duplicate rows in a result"
        hits += len(set(ids.tolist()) & set(t[:k].tolist()))
    io: dict[str, list[int]] = {"iops": [], "requests": [], "bytes_read": []}
    for q in queries[:io_queries]:
        nearest = {"column": "vector", "q": q, "k": k, "nprobes": nprobes}
        if refine:
            nearest["refine_factor"] = refine
        plan = ds.scanner(nearest=nearest, columns=["id"]).analyze_plan()
        for name, value in io_totals(plan).items():
            io[name].append(value)
    return {
        "recall": hits / (k * len(queries)),
        "p50_ms": statistics.median(latencies) * 1e3,
        **{name: float(np.mean(values)) for name, values in io.items()},
    }


def main() -> None:
    """Build both indices and print recall and I/O per probe count."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("hdf5", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--partitions", type=int, default=1024)
    parser.add_argument("--sub-vectors", type=int, default=16)
    parser.add_argument("--soar-lambda", type=float, default=1.0)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--refine", type=int, default=None)
    parser.add_argument("--queries", type=int, default=500)
    parser.add_argument("--io-queries", type=int, default=50)
    parser.add_argument("--nprobes", type=int, nargs="+", default=[4, 8, 16, 32])
    args = parser.parse_args()

    from prepare import to_table

    with h5py.File(args.hdf5, "r") as f:
        train = np.asarray(f["train"], dtype=np.float32)
        queries = np.asarray(f["test"][: args.queries], dtype=np.float32)
        truth = np.asarray(f["neighbors"][: args.queries])
    table = to_table(train)
    args.out.mkdir(parents=True, exist_ok=True)
    variants = {"single": None, f"soar{args.soar_lambda:g}": args.soar_lambda}
    for name, soar in variants.items():
        build(table, args.out / f"{name}.lance", args.partitions, args.sub_vectors, soar)

    print(
        f"{'index':10} {'nprobes':>7} {'recall':>7} {'p50 ms':>7} "
        f"{'iops':>8} {'requests':>8} {'MiB read':>9}"
    )
    for nprobes in args.nprobes:
        for name in variants:
            r = evaluate(
                args.out / f"{name}.lance",
                queries,
                truth,
                args.k,
                nprobes,
                args.refine,
                args.io_queries,
            )
            print(
                f"{name:10} {nprobes:7d} {r['recall']:7.4f} {r['p50_ms']:7.2f} "
                f"{r['iops']:8.0f} {r['requests']:8.0f} {r['bytes_read'] / 2**20:9.2f}"
            )


if __name__ == "__main__":
    main()
