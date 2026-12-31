# Phase 3 run ledger

Work in this directory concerns three one-gate layers. The earlier product-network runs have a [separate ledger](../phase2/run-log.md). All times in UTC. Source retrieval issues are recorded separately from experiments. No paper drafting or model uploads.

## 1 · Literature and equation check, 31 December 2026

- [Search log](search/queries.csv) includes unavailable searches. Public full texts were read selectively. Direct OpenReview access to one additional cross-layer lead failed, as recorded in the [review](01-prior.md). An initial Zenodo concept-DOI PDF URL returned 404. The record's versioned public file link worked.
- Numerical criteria were written in [the stationarity note](01-stationarity.md) before checking. First invocation computed a gradient at $T=4$ then stopped before writing any row because mpmath has no top-level hessian routine. Replaced that call with mixed derivatives via mp.diff. Same protocol, four completed points, [all rows](results/stationary.csv). No trained models in this check.

## 2 · Pretrained measurement

- Retrieved metadata and file sizes with the public HF API and checked model configs and byte ranges. Only the three pinned models in [the protocol](02-protocol.md) had their cosines measured. The availability screen also checked config or repository metadata for llama-160m, SmolLM-135M, TinyLlama v1.1, Qwen3-0.6B and OLMo-1B-hf. Pinned public files are verified by SHA256 before use. No model code executed.
- A 96-row synthetic unit test with one zero gate checked direct off-diagonal means before inference. The [independent verifier](code/verify_checkpoints.py) includes this test and the stratified control. While downloads completed, ran the fixed pipeline first on SmolLM2 and then on SmolLM2 and Pleias together, checking selected BF16 rows independently in each layer. No threshold or inclusion changes.
- Full three-model run gave 229,376 pairs in each coordinate system. The earlier one- and two-model output tables and decompressed signed rows match the prefixes of the complete [results](02-checkpoints.md) exactly. Checked independent scalar decoding and SciPy cosine on the first, middle and last neuron of every layer, both coordinates, and recomputed summaries. All passed. Repeated computations verify the same records, with no additional observations.

## 3 · Training grid

- The [protocol](03-protocol.md), [configuration](code/training.json), data and update code were pushed in 1c92897 before running. [Preflight](code/check_training.py) uses a separate 15-example, width-7 fixture, no tuning. It checks 77 finite-difference gradients per gate. Maximum absolute errors were 2.423e−10 (bilinear), 1.791e−10 (ReGLU), 1.702e−10 (SwiGLU). It includes five-step sign/endpoint unit checks under GD and Adam, input and target checks, scale and antipodal identities. No pilot fits.
- Single full grid under the locked configuration, 1,020 distinct fits in 126 s wall time (three single-thread workers). No failed fits or reruns for tuning. [Raw fits](results/fits.csv), [523,260 train values](results/losses.csv.gz), [11,220 snapshots](results/traces.csv.gz). All 29 half-error misses are retained with half = −1. Five seeds per setting, paired by design.
- [Verification](code/verify_training.py) reconstructed all crossing times, areas and snapshots, checked data fingerprints and scale matching, and independently recomputed primary paired intervals. The first summary emitted empty-median warnings for three fully censored control groups. The summary now explicitly leaves those medians empty. An extra Holm sensitivity column was added for drift. Same fits, no change to the decision rule.

## 4 · Theory and new settings

- The forecast uses the [parameter-free formula](04-prediction.md). Before any tree data, published six analytic crossing times, paired comparison design and scoring criteria in 3597f88. A [160-node product Gauss–Hermite check](code/check_forecast.py) of energy and Hermite projections recovered rates and energies with maximum absolute difference 8.44e−15. Direct scalar recursions checked the sign at every integer step through the late point. The [local angle identity](03-why-alignment.md) was checked separately after the main training grid using a synthetic symmetric gradient fixture. It is explanatory, outside the prospective tree test.
- Extra literature lookups F and H are recorded in the [priority note](04-priority.md). Two mistyped lookup identifiers returned unrelated works on wireless computing and matrix completion. Neither was used. Relevant sources were checked at their exact linked identifiers.
- Executed the locked [fresh settings](code/trees.json) once, 360 fits in 354 s wall time with three workers (last portion overlapped a verification job). No failures or exclusions. [34,080 training losses](results/tree_losses.csv.gz), [9,420 snapshots](results/tree_traces.csv.gz), [all fits](results/tree_fits.csv), [scored results](04-results.md). The separately coded audit checked target matrices, initialization, update counts, crossings, endpoint intervals and signs. Added one post hoc descriptive reduction of existing endpoint logs to compare train vs test differences, then re-scored and re-verified. No new trials or changes to the criteria.

## 5 · Reproducibility and decision, 31 December 2026

- A separate single-worker replay of the 1,020 training fits took 482 s with other verification jobs sharing the CPU. All nine grid CSV or compressed CSV files were byte-identical to the three-worker results.
- Ran `python3 phase3/code/reproduce.py` in a fresh output directory. It used the pinned local model cache after hash verification, redid all checkpoint measurements and both sets of fits (1,020 + 360), and ran the numerical audits. Wall time was 617 s on this four-CPU, 16 GiB machine with no GPU. All **25 tables and 4 figures** matched byte for byte. This includes the post-grid angular check. Replays were kept separate from the original sample sizes.
- Rechecked the headline counts, gains and time differences against raw rows, matched the 23 referenced arXiv versions to the downloaded text, and verified the relative links and search counts. The phase ends at the [decision](README.md). No new task settings were added after the forecast test.
