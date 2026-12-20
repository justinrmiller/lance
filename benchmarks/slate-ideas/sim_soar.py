"""Simulate multi-partition IVF assignment (Phase 2: SOAR-style spilling).

Uses the trained IVF centroids of an existing Lance index and replays three
assignment schemes over the whole base set:

* ``single``: each vector lives in its nearest partition (Lance today).
* ``nearest2``: plus the second-nearest partition (naive spilling).
* ``soar``: plus the partition minimizing the SOAR loss
  ``||x - c'||^2 + lambda * <r, x - c'>^2 / ||r||^2`` with ``r = x - c1``,
  which favours a secondary centroid whose residual is orthogonal to the
  primary one (Sun et al., "SOAR", NeurIPS 2023).

For each query the partitions are probed in centroid-distance order. The
reported metrics are the partition recall (fraction of the true top-k present
in the probed partitions, the ceiling for any quantizer and refine step), the
probes (one range request each on object storage) and the index entries
scanned (bytes read and distance computations, duplicates included).
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import h5py
import lance
import numpy as np

CHUNK = 65_536


def sq_dists(x: np.ndarray, c: np.ndarray, c_norms: np.ndarray) -> np.ndarray:
    """Squared L2 distances between rows of ``x`` and rows of ``c``."""
    x_norms = np.einsum("ij,ij->i", x, x)[:, None]
    return np.maximum(x_norms - 2.0 * (x @ c.T) + c_norms[None, :], 0.0)


def assign(
    base: np.ndarray, centroids: np.ndarray, lam: float, shortlist: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return primary, nearest-other and SOAR secondary partition per vector."""
    c_norms = np.einsum("ij,ij->i", centroids, centroids)
    primary = np.empty(len(base), dtype=np.int32)
    nearest2 = np.empty(len(base), dtype=np.int32)
    soar = np.empty(len(base), dtype=np.int32)
    for start in range(0, len(base), CHUNK):
        x = base[start : start + CHUNK]
        d = sq_dists(x, centroids, c_norms)
        top = np.argpartition(d, shortlist, axis=1)[:, : shortlist + 1]
        top_d = np.take_along_axis(d, top, axis=1)
        order = np.argsort(top_d, axis=1)
        top = np.take_along_axis(top, order, axis=1)
        top_d = np.take_along_axis(top_d, order, axis=1)
        p = top[:, 0]
        primary[start : start + len(x)] = p
        nearest2[start : start + len(x)] = top[:, 1]

        r = x - centroids[p]  # (n, dim)
        r_norm = np.maximum(np.einsum("ij,ij->i", r, r), 1e-12)
        cand = top[:, 1:]  # (n, shortlist)
        # <r, x - c'> = <r, x> - <r, c'>
        r_dot_x = np.einsum("ij,ij->i", r, x)[:, None]
        r_dot_c = np.einsum("ij,ikj->ik", r, centroids[cand])
        parallel = (r_dot_x - r_dot_c) ** 2 / r_norm[:, None]
        loss = top_d[:, 1:] + lam * parallel
        soar[start : start + len(x)] = np.take_along_axis(
            cand, np.argmin(loss, axis=1)[:, None], axis=1
        )[:, 0]
    return primary, nearest2, soar


def evaluate(
    name: str,
    assignments: list[np.ndarray],
    queries: np.ndarray,
    truth: np.ndarray,
    centroids: np.ndarray,
    probes_list: list[int],
) -> None:
    """Print partition recall and scanned entries for each probe count."""
    num_partitions = len(centroids)
    sizes = np.zeros(num_partitions, dtype=np.int64)
    for a in assignments:
        sizes += np.bincount(a, minlength=num_partitions)
    # Partition membership of each ground-truth row, as a boolean matrix.
    member = np.zeros((len(queries), truth.shape[1], num_partitions), dtype=bool)
    for a in assignments:
        rows = a[truth]  # (q, k)
        np.put_along_axis(member, rows[..., None], True, axis=2)

    c_norms = np.einsum("ij,ij->i", centroids, centroids)
    ranked = np.argsort(sq_dists(queries, centroids, c_norms), axis=1)
    entries = len(np.concatenate(assignments))
    print(f"{name}: index entries={entries:,} max partition={int(np.max(sizes)):,}")
    for probes in probes_list:
        probed = ranked[:, :probes]
        hit = np.take_along_axis(member, probed[:, None, :].repeat(truth.shape[1], 1), axis=2)
        recall = hit.any(axis=2).mean()
        scanned = sizes[probed].sum(axis=1).mean()
        print(f"  nprobes={probes:4d} partition_recall={recall:.4f} scanned={scanned:10,.0f}")


def main() -> None:
    """Load data, assign under each scheme and report the comparison."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("hdf5", type=Path)
    parser.add_argument("dataset", type=Path, help="Lance dataset with a trained IVF index")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--queries", type=int, default=1000)
    parser.add_argument("--lam", type=float, default=1.0)
    parser.add_argument("--shortlist", type=int, default=16)
    args = parser.parse_args()

    os.environ.setdefault("LANCE_INCLUDE_VECTOR_CENTROIDS", "true")
    ds = lance.dataset(args.dataset)
    index_name = ds.describe_indices()[0].name
    stats = ds.stats.index_stats(index_name)
    centroids = np.asarray(stats["indices"][0]["centroids"], dtype=np.float32)

    with h5py.File(args.hdf5, "r") as f:
        base = np.asarray(f["train"], dtype=np.float32)
        queries = np.asarray(f["test"][: args.queries], dtype=np.float32)
        truth = np.asarray(f["neighbors"][: args.queries, : args.k])

    primary, nearest2, soar = assign(base, centroids, args.lam, args.shortlist)
    probes_list = [1, 2, 4, 8, 16, 32, 64]
    evaluate("single", [primary], queries, truth, centroids, probes_list)
    evaluate("nearest2", [primary, nearest2], queries, truth, centroids, probes_list)
    evaluate(f"soar lambda={args.lam}", [primary, soar], queries, truth, centroids, probes_list)


if __name__ == "__main__":
    main()
