# Slate-ANN ideas: offline simulations

## What Slate-ANN actually does

From the preprint ([arXiv 2612.00002](https://arxiv.org/abs/2612.00002)) and
[the repository](https://github.com/microsoft/Slate-ANN) (v0.0.1, single
author). Several of the plan's assumptions needed correcting:

* **PQ fetch gate:** PQ codes (16 B/vector) stay in RAM. ADC distances pick
  which exact vectors to batch-fetch *at every graph hop*, and exact distances
  steer the traversal (LEANN-style). It is not a final rerank, so porting it to
  Lance's refine step is our own adaptation, not Slate's design. Neither the
  paper nor the repo gives a threshold rule, defaults or a reads-vs-recall
  ablation.
* **IVF backend:** the docs say "soft-assigned posting lists" without saying
  how many partitions per vector or which rule. SOAR is our choice, not
  something Slate validated.
* **Storage:** narrow vectors are stored on disk (int8: a 4-byte per-vector scale
  `max|x|/127` followed by the codes, 132 B at 128-d) in 64 KiB blocks that
  vectors never straddle. Vectors are relabeled in Cuthill-McKee-style BFS
  order. The "elevator" scheduler sorts, de-duplicates and coalesces adjacent
  blocks into runs, which lance-io already does.
* **Measurements:** SIFT-1M only, on a 7200-rpm SATA HDD plus tmpfs. NVMe
  numbers are modelled, not measured. **No object storage was evaluated.** The
  DiskANN query numbers are published figures, because its local query path
  deadlocked. No bytes-per-query or hop counts are reported, and the headline
  uses a non-default PQ setting (m=32).

Implication: there is no Slate S3 baseline to benchmark against, and Slate's
wins are seek-bound (HDD). Phase 0 should benchmark Lance against itself on
requests and bytes per query, not against Slate.

Before changing Lance, these scripts replay two proposed ideas against real
candidate pools, using the released `pylance` with numpy:

| Script | Idea | Question |
| --- | --- | --- |
| `sim_refine.py` | Phase 1: adaptive refine | Can approximate distances decide which raw vectors to fetch, instead of a fixed `k * refine_factor`? |
| `sim_soar.py` | Phase 2: multi-partition IVF assignment | Does a second (SOAR) assignment reach the same recall with fewer probed partitions? |

```shell
uv sync
curl -O http://ann-benchmarks.com/sift-128-euclidean.hdf5
uv run python prepare.py sift-128-euclidean.hdf5 data --index-types IVF_PQ
uv run python sim_refine.py sift-128-euclidean.hdf5 data/ivf_pq.lance
uv run python sim_soar.py sift-128-euclidean.hdf5 data/ivf_pq.lance
```

## Results: SIFT-1M, IVF 1024 partitions, k=10, 1,000 queries

### Phase 1: adaptive refine (nprobes=32, pool = 500 candidates)

"Fetched" is the number of raw vectors read per query. Each one is a random row
read, so it stands in for requests and bytes on object storage. "Rounds" is the
number of serial fetch rounds.

PQ16 (coarse codes):

| Policy | Recall@10 | Fetched (mean) | Fetched (p99) | Rounds |
| --- | --- | --- | --- | --- |
| fixed rf=5 | 0.912 | 50 | 50 | 1 |
| fixed rf=10 | 0.954 | 100 | 100 | 1 |
| margin tau=0.2 | 0.955 | 97 | 266 | 1 |
| two_stage s=2 safety=1.5 | 0.948 | 135 | 500 | 2 |
| oracle (perfect per-query depth) | 0.972 | 60 | n/a | n/a |

PQ32 (finer codes):

| Policy | Recall@10 | Fetched (mean) | Fetched (p99) | Rounds |
| --- | --- | --- | --- | --- |
| fixed rf=2 | 0.902 | 20 | 20 | 1 |
| fixed rf=5 | 0.966 | 50 | 50 | 1 |
| margin tau=0.1 | 0.953 | 32 | 69 | 1 |
| two_stage s=3 safety=1.0 | 0.959 | 36 | 83 | 2 |

What this shows:

* With coarse PQ codes, no policy that uses approximate distances beats a
  fixed refine factor at the same mean fetch count. Policies with a gap,
  quantile error or relative threshold were also tried and also lost. The
  adaptive policies make p99 fetch counts much larger, which is worse for tail
  latency on S3.
* The headroom is real: the oracle needs 60 fetches on average instead of 500.
  The approximate distances just don't predict which queries need depth.
* With finer codes the gain appears: about 20-30% fewer fetches at equal
  recall. `margin` keeps one round; `two_stage` pays a second serial round,
  which costs an extra request latency on S3.
* So Phase 1's payoff scales with the accuracy of the code used to pick
  candidates. That couples it to Phase 3 (a finer in-index code), which
  upstream partly has as `quantized_refine_factor` (IVF_RQ, IVF_SQ,
  IVF_HNSW_SQ).

### Phase 2: SOAR assignment (partition recall ceiling)

| Scheme | Entries | nprobes=8 | nprobes=16 | nprobes=32 |
| --- | --- | --- | --- | --- |
| single (today) | 1.0M | 0.810 (8.0k scanned) | 0.915 (16.0k) | 0.973 (32.0k) |
| nearest-2 spill | 2.0M | 0.904 (16.2k) | 0.967 (32.4k) | 0.992 (64.7k) |
| SOAR, lambda=1 | 2.0M | 0.924 (15.7k) | 0.977 (31.4k) | 0.996 (62.6k) |

What this shows:

* At equal recall, SOAR halves the probes (16 vs 32 for about 0.975). Each
  probe is one range request, so request count per query halves.
* At equal entries scanned (bytes and distance computations), SOAR gains only
  about 1 point (0.924 vs 0.915 at about 16k). The win is requests, not bytes.
* Naive nearest-2 spilling loses to single assignment at equal bytes. The
  orthogonality term in SOAR is what makes spilling worth it.
* These are recall ceilings before quantization and refine. End-to-end recall
  also needs de-duplication of row ids across probed partitions.

### Phase 2 end-to-end: SOAR prototype in Lance (`e2e_soar.py`)

This uses a pylance built from this branch. Setup: SIFT-1M, IVF_PQ with 1024
partitions and PQ16, k=10, refine_factor=10, 500 queries for recall and
latency, 50 queries for I/O from `analyze_plan`, and the index cache disabled
so every query reads its partitions. It runs on local disk, so latency is not
representative of S3, but request counts are.

| Index | nprobes | Recall@10 | Partition requests | Partition KiB | Total requests | p50 ms |
| --- | --- | --- | --- | --- | --- | --- |
| single | 16 | 0.890 | 16 | 353 | 27.5 | 7.1 |
| single | 32 | 0.953 | 32 | 702 | 43.5 | 8.2 |
| SOAR λ=1 | 8 | 0.904 | 8 | 325 | 19.4 | 6.7 |
| SOAR λ=1 | 16 | **0.958** | **16** | **646** | **27.5** | 7.6 |

* **SOAR matches the simulation:** at 16 probes it beats single assignment at
  32 (0.958 vs 0.953) with half the partition requests, 8% fewer partition
  bytes and 37% fewer total requests per query. The same holds at 8 vs 16
  probes (0.904 vs 0.890).
* **Same probes, higher recall:** at equal nprobes, SOAR adds 2-15 points
  (e.g. 0.794 vs 0.645 at 4 probes).
* **Without refine** (refine_factor=1), recall is capped by PQ16 near 0.56.
  SOAR still adds 4-7 points.
* **Costs:** the index is 42 MB instead of 22 MB (raw data is 491 MB), the
  build took 12.1 s instead of 7.3 s, and each probed partition is about 1.85x
  larger.

### Phase 2: λ sweep (`sim_soar.py --lam`, `e2e_soar.py --soar-lambda`)

λ weights the SOAR penalty on a secondary residual parallel to the primary
one; λ = 0 is plain nearest-2 spilling. The end-to-end run uses the same setup
as above (IVF_PQ, 1,024 partitions, PQ16, k=10, refine factor 10, 500
queries) with a pylance built from commit 3a91707d4. The L2 spill rule has not
changed since that commit.

End-to-end recall@10:

| nprobes | single | λ=0 | λ=0.5 | λ=1 | λ=2 | λ=4 | rebuild gap (pts) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2 | 0.485 | 0.618 | **0.638** | 0.637 | 0.600 | 0.569 | 1.4 |
| 4 | 0.645 | 0.756 | 0.784 | **0.794** | 0.768 | 0.748 | 0.8 |
| 8 | 0.789 | 0.880 | 0.896 | **0.904** | 0.894 | 0.869 | 0.7 |
| 16 | 0.890 | 0.950 | 0.957 | **0.958** | 0.952 | 0.943 | 0.1 |
| 32 | 0.953 | 0.976 | **0.982** | 0.977 | 0.976 | 0.973 | 0.2 |

"Rebuild gap" is the difference in points between two independent λ=1 builds; k-means
is unseeded, so every build trains different centroids. For the single index
the gap was up to 1.7 points at 2 probes.

Partition KiB read per query at 16 probes falls as λ grows (676, 662, 646,
629, 607 for λ = 0 to 4): a larger λ sends copies further from the query's
neighbourhood. Request counts are the same for every λ.

Partition-recall ceiling from the simulation (1,000 queries):

| nprobes | λ=0 | λ=0.25 | λ=0.5 | λ=1 | λ=1.5 | λ=2 | λ=4 | λ=8 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2 | 0.651 | 0.665 | **0.668** | 0.660 | 0.652 | 0.645 | 0.626 | 0.611 |
| 8 | 0.904 | 0.917 | 0.923 | **0.924** | 0.922 | 0.920 | 0.914 | 0.908 |
| 16 | 0.967 | 0.972 | 0.976 | **0.977** | **0.977** | 0.976 | 0.974 | 0.973 |
| 32 | 0.992 | 0.994 | 0.995 | 0.996 | 0.996 | **0.997** | 0.996 | 0.996 |

What this shows:

* **λ = 0.5 to 1 is the best range**, and within it the differences are inside
  the rebuild gap. λ = 1 stays the default.
* **Some orthogonality matters:** nearest-2 (λ = 0) trails λ = 0.5 to 1 by 3.8
  points at 4 probes and 2.4 at 8, well outside the rebuild gap. At 2 probes
  the deficit (2.0) is only just outside it.
* **Too much hurts more end to end than the ceiling suggests.** At 16 probes
  the simulation puts λ = 4 only 0.3 points below λ = 1, but end to end it is
  1.6 points below. The copy's mean squared residual grows from 1.11× the
  primary's at λ = 0 to 1.16× at λ = 1 and 1.26× at λ = 4, so its PQ code is
  coarser. That fits the gap but has not been isolated.
* **No single λ wins at every probe count.** In the simulation the best value
  moves from 0.25 to 0.5 at 1 to 2 probes up to 1 to 1.5 at 8 to 16. End to end,
  λ = 0.5 is level with λ = 1 at 2 and 16 probes, 1 point behind at 4 and 8,
  and 0.5 ahead at 32.
* The simulator scores only the 16 nearest centroids as secondaries; Lance
  scans all of them. A 64-centroid shortlist gives the same recall within
  0.001, so the shortcut does not bias the simulation. It also suggests a
  cheaper build: scanning only the nearest few dozen centroids should be enough.
