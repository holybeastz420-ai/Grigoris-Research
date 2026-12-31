# Phase 3 run ledger

Work in this directory concerns three one-gate layers. The earlier product-network runs have a [separate ledger](../phase2/run-log.md). All times in UTC. Source retrieval issues are recorded separately from experiments. No paper drafting or model uploads.

## 1 · Literature and equation check, 31 December 2026

- [Search log](search/queries.csv) includes unavailable searches. Public full texts were read selectively. Direct OpenReview access to one additional cross-layer lead failed, as recorded in the [review](01-prior.md). An initial Zenodo concept-DOI PDF URL returned 404. The record's versioned public file link worked.
- Numerical criteria were written in [the stationarity note](01-stationarity.md) before checking. First invocation computed a gradient at $T=4$ then stopped before writing any row because mpmath has no top-level hessian routine. Replaced that call with mixed derivatives via mp.diff. Same protocol, four completed points, [all rows](results/stationary.csv). No trained models in this check.
## 2 · Pretrained measurement

- Retrieved metadata and file sizes with the public HF API and checked model configs and byte ranges. Only the three pinned models in [the protocol](02-protocol.md) had their cosines measured. The availability screen also checked config or repository metadata for llama-160m, SmolLM-135M, TinyLlama v1.1, Qwen3-0.6B and OLMo-1B-hf. Pinned public files are verified by SHA256 before use. No model code executed.
- A 96-row synthetic unit test with one zero gate checked direct off-diagonal means before inference. The [independent verifier](code/verify_checkpoints.py) includes this test and the stratified control. While downloads completed, ran the fixed pipeline first on SmolLM2 and then on SmolLM2 and Pleias together, checking selected BF16 rows independently in each layer. No threshold or inclusion changes.
- Full three-model run gave 229,376 pairs in each coordinate system. The earlier one- and two-model output tables and decompressed signed rows match the prefixes of the complete [results](02-checkpoints.md) exactly. Checked independent scalar decoding and SciPy cosine on the first, middle and last neuron of every layer, both coordinates, and recomputed summaries. All passed. Repeated computations verify the same records, with no additional observations.
