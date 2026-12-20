"""Simulate refine policies on real ANN candidate pools (Phase 1: adaptive refine).

For each query the index returns a pool of ``k * max_rf`` candidates ranked by
approximate (quantized) distance. Exact distances are computed locally, so every
policy below can be replayed without re-running the search:

* ``fixed``: today's behaviour -- fetch the top ``k * rf`` raw vectors.
* ``margin``: one round -- fetch candidates whose approximate distance is
  within ``(1 + tau)`` of the k-th approximate distance.
* ``two_stage``: fetch the top ``s * k`` first, learn the per-query
  approximation error from them, then fetch only the remaining candidates
  that could still beat the k-th exact distance.

Each fetched candidate is one random row read from the data files, so
"fetched" is a proxy for requests and bytes per query on object storage, and
"rounds" counts the serial round trips the refine step needs.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import h5py
import lance
import numpy as np


@dataclass
class Pool:
    """One query's candidate pool, sorted by approximate distance."""

    ids: np.ndarray  # int64 row ids
    approx: np.ndarray  # float32 approximate distances
    exact: np.ndarray  # float32 exact distances
    truth: set[int]  # ground-truth top-k ids


@dataclass
class Outcome:
    """Aggregate result of one policy over all queries."""

    policy: str
    recall: float
    mean_fetched: float
    p99_fetched: float
    rounds: int


# A policy maps a pool to (fetched mask over the pool, number of serial rounds).
Policy = Callable[[Pool, int], tuple[np.ndarray, int]]


def fixed(rf: int) -> Policy:
    """Fetch the ``k * rf`` best candidates by approximate distance."""

    def run(pool: Pool, k: int) -> tuple[np.ndarray, int]:
        mask = np.zeros(len(pool.ids), dtype=bool)
        mask[: k * rf] = True
        return mask, 1

    return run


def margin(tau: float) -> Policy:
    """Fetch candidates within a relative margin of the k-th approximate distance."""

    def run(pool: Pool, k: int) -> tuple[np.ndarray, int]:
        threshold = pool.approx[k - 1] * (1.0 + tau)
        mask = pool.approx <= threshold
        mask[:k] = True
        return mask, 1

    return run


def two_stage(first: int, safety: float) -> Policy:
    """Fetch ``first * k``, then only candidates that could still enter the top-k.

    A candidate ``c`` can beat the current k-th exact distance ``d_k`` only if
    ``approx_c - err_c < d_k``. The error is unknown for unfetched rows, so it
    is estimated as ``safety`` times the largest overestimate seen in stage 1.
    """

    def run(pool: Pool, k: int) -> tuple[np.ndarray, int]:
        n_first = min(first * k, len(pool.ids))
        mask = np.zeros(len(pool.ids), dtype=bool)
        mask[:n_first] = True
        seen_exact = pool.exact[:n_first]
        d_k = np.partition(seen_exact, k - 1)[k - 1]
        overestimate = float(np.max(pool.approx[:n_first] - seen_exact, initial=0.0))
        more = pool.approx < d_k + safety * max(overestimate, 0.0)
        more[:n_first] = False
        if not more.any():
            return mask, 1
        return mask | more, 2

    return run


def load_pools(
    ds: lance.LanceDataset,
    train: np.ndarray,
    queries: np.ndarray,
    neighbors: np.ndarray,
    k: int,
    pool_size: int,
    nprobes: int,
) -> list[Pool]:
    """Run the ANN search once per query and attach exact distances."""
    pools = []
    for q, truth in zip(queries, neighbors, strict=True):
        table = ds.to_table(
            nearest={"column": "vector", "q": q, "k": pool_size, "nprobes": nprobes},
            columns=["id", "_distance"],
        )
        ids = table["id"].to_numpy()
        approx = table["_distance"].to_numpy().astype(np.float32)
        order = np.argsort(approx, kind="stable")
        ids, approx = ids[order], approx[order]
        diff = train[ids] - q
        exact = np.einsum("ij,ij->i", diff, diff).astype(np.float32)
        pools.append(Pool(ids, approx, exact, set(truth[:k].tolist())))
    return pools


def evaluate(name: str, policy: Policy, pools: list[Pool], k: int) -> Outcome:
    """Replay ``policy`` on every pool and aggregate recall@k and fetch counts."""
    hits = 0
    fetched = []
    max_rounds = 0
    for pool in pools:
        mask, rounds = policy(pool, k)
        chosen = np.flatnonzero(mask)
        top = chosen[np.argsort(pool.exact[chosen], kind="stable")[:k]]
        hits += len(pool.truth.intersection(pool.ids[top].tolist()))
        fetched.append(len(chosen))
        max_rounds = max(max_rounds, rounds)
    fetched_arr = np.asarray(fetched)
    return Outcome(
        policy=name,
        recall=hits / (k * len(pools)),
        mean_fetched=float(fetched_arr.mean()),
        p99_fetched=float(np.percentile(fetched_arr, 99)),
        rounds=max_rounds,
    )


def main() -> None:
    """Build pools, replay every policy and print a comparison table."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("hdf5", type=Path)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--max-rf", type=int, default=50)
    parser.add_argument("--nprobes", type=int, default=32)
    parser.add_argument("--queries", type=int, default=1000)
    parser.add_argument("--json", type=Path, help="Also write results to this file")
    args = parser.parse_args()

    with h5py.File(args.hdf5, "r") as f:
        train = np.asarray(f["train"], dtype=np.float32)
        queries = np.asarray(f["test"][: args.queries], dtype=np.float32)
        neighbors = np.asarray(f["neighbors"][: args.queries])

    ds = lance.dataset(args.dataset)
    pools = load_pools(ds, train, queries, neighbors, args.k, args.k * args.max_rf, args.nprobes)

    # Where do the true top-k land in approximate order? This bounds how deep
    # any policy has to read.
    ranks = []
    for pool in pools:
        position = {int(row): i for i, row in enumerate(pool.ids)}
        ranks.extend(position[t] for t in pool.truth if t in position)
    ranks_arr = np.asarray(ranks)
    print(
        f"true top-{args.k} rank in approx order: p50={np.percentile(ranks_arr, 50):.0f} "
        f"p90={np.percentile(ranks_arr, 90):.0f} p99={np.percentile(ranks_arr, 99):.0f} "
        f"found_in_pool={len(ranks_arr) / (args.k * len(pools)):.3f}"
    )

    policies: list[tuple[str, Policy]] = [
        (f"fixed rf={rf}", fixed(rf)) for rf in (1, 2, 5, 10, 20, args.max_rf)
    ]
    policies += [(f"margin tau={tau}", margin(tau)) for tau in (0.05, 0.1, 0.2, 0.3, 0.5)]
    policies += [
        (f"two_stage s={s} safety={safety}", two_stage(s, safety))
        for s in (1, 2, 3)
        for safety in (1.0, 1.5, 2.0)
    ]

    results = [evaluate(name, policy, pools, args.k) for name, policy in policies]
    print(f"{'policy':34} {'recall':>7} {'fetched':>8} {'p99':>6} {'rounds':>6}")
    for r in results:
        print(
            f"{r.policy:34} {r.recall:7.4f} {r.mean_fetched:8.1f} {r.p99_fetched:6.0f} "
            f"{r.rounds:6d}"
        )
    if args.json:
        args.json.write_text(json.dumps([asdict(r) for r in results], indent=2))


if __name__ == "__main__":
    main()
