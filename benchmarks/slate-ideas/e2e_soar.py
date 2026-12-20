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

METRIC_PATTERN = re.compile(
    r"\b(iops|requests|bytes_read|partitions_searched)=([\d.]+)(?: ([KMGB]))?"
)
SUFFIX = {None: 1.0, "K": 1e3, "M": 1e6, "G": 1e9, "B": 1e9}
# Plan nodes whose I/O is reported separately: probed index partitions, and
# the raw vectors the refine step reads. Everything else (index open, final
# column take) is reported only in the total.
STAGES = {"ann": "ANNSubIndex", "refine": "projection=[vector]"}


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


def io_totals(plan: str) -> dict[str, float]:
    """I/O counters of an ``analyze_plan`` rendering, per stage and in total.

    Keys are ``<stage>_<metric>`` for the stages in ``STAGES`` and
    ``total_<metric>`` for the sum over every node.
    """
    totals: dict[str, float] = {}
    for line in plan.splitlines():
        stages = ["total"] + [s for s, marker in STAGES.items() if marker in line]
        for name, value, suffix in METRIC_PATTERN.findall(line):
            amount = float(value) * SUFFIX[suffix or None]
            for stage in stages:
                key = f"{stage}_{name}"
                totals[key] = totals.get(key, 0.0) + amount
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
    io: dict[str, list[float]] = {}
    for q in queries[:io_queries]:
        nearest = {"column": "vector", "q": q, "k": k, "nprobes": nprobes}
        if refine:
            nearest["refine_factor"] = refine
        plan = ds.scanner(nearest=nearest, columns=["id"]).analyze_plan()
        for name, value in io_totals(plan).items():
            io.setdefault(name, []).append(value)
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
    parser.add_argument(
        "--soar-lambda",
        type=float,
        nargs="+",
        default=[1.0],
        help="one SOAR index is built per value; 0 is nearest-2 spilling",
    )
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
    variants: dict[str, float | None] = {"single": None}
    variants.update({f"soar{lam:g}": lam for lam in args.soar_lambda})
    for name, soar in variants.items():
        # Existing indices are kept, so a sweep can add values to an earlier run.
        build(table, args.out / f"{name}.lance", args.partitions, args.sub_vectors, soar)

    print(f"k={args.k} refine_factor={args.refine}")
    print(
        f"{'index':10} {'nprobes':>7} {'recall':>7} {'p50 ms':>7} "
        f"{'ann req':>8} {'ann KiB':>8} {'ref iops':>8} {'ref req':>8} "
        f"{'tot req':>8} {'tot KiB':>8}"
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
                f"{r.get('ann_requests', 0):8.1f} {r.get('ann_bytes_read', 0) / 1024:8.0f} "
                f"{r.get('refine_iops', 0):8.1f} {r.get('refine_requests', 0):8.1f} "
                f"{r.get('total_requests', 0):8.1f} {r.get('total_bytes_read', 0) / 1024:8.0f}"
            )


if __name__ == "__main__":
    main()
