# Phase 3 run ledger

Work in this directory concerns three one-gate layers. The earlier product-network runs have a [separate ledger](../phase2/run-log.md). All times in UTC. Source retrieval issues are recorded separately from experiments. No paper drafting or model uploads.

## 1 · Literature and equation check, 31 December 2026

- [Search log](search/queries.csv) includes unavailable searches. Public full texts were read selectively. Direct OpenReview access to one additional cross-layer lead failed, as recorded in the [review](01-prior.md). An initial Zenodo concept-DOI PDF URL returned 404. The record's versioned public file link worked.
- Numerical criteria were written in [the stationarity note](01-stationarity.md) before checking. First invocation computed a gradient at $T=4$ then stopped before writing any row because mpmath has no top-level hessian routine. Replaced that call with mixed derivatives via mp.diff. Same protocol, four completed points, [all rows](results/stationary.csv). No trained models in this check.
