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
