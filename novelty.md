# Phase 1 · Attempts to rule out the five leading ideas

31 December 2026 · [Ranking and all 16 candidates](ideas.md) · [Mathematical checks](analysis.md) · [Author ledger](papers.md)

The five tables compare the closest **works I could identify and assess** for each claim. “Full” follows the ledger. “Targeted” means I checked the named statement, section or passage in the text. “Abstract” and “record” indicate more limited access. None of the targeted or abstract checks constitutes a full reading. Findings concern the indicated versions. I would repeat the search on a chosen claim before submission.

## Search scope

I reused the [103 original queries, exact terms and replay links](.phase1/search-log.csv), [title records](.phase1/search-hits.csv), [repositories](.phase1/github-results.csv) and [bidirectional citation records](.phase1/citation-hits.csv). I added [30 arXiv queries](.phase1/additional-searches.csv) with [209 title rows](.phase1/additional-hits.csv) to test alternative terminology. These are counts before deduplication. The targeted checks below draw on title filtering, abstracts, selected full-text sections and the original reading notes. Query matches alone are not evidence of a result.

| Topic | Original paired arXiv and OpenReview IDs | Scholar IDs | GitHub IDs | New arXiv IDs | July–December 2026 arXiv / OpenReview rows |
|---|---|---|---|---|---|
| M | M0–7 | M-GS1–3 | M-GH1–4 | M8–16 | 27 / 14 |
| E | E0–5 | E-GS4–6 | E-GH1–4 | E6–13 | 3 / 13 |
| S | S0–5 | S-GS7–9 | S-GH1–4 | S6–10 | 98 / 16 |
| C | C0–5 | C-GS10–12 | C-GH1–4 | C6–9 | 106 / 19 |
| A | A0–5 | A-GS13–15 | A-GH1–4 | A6–9 | 30 / 18 |

The last column counts original date-filtered arXiv searches M7, E4, S5, C5, A5 and OpenReview creation dates across each topic. The fourth GitHub queries filtered by creation date from July 1. Scholar supplied three queries per topic plus four bibliography checks. Only notes and selected leads survive for Scholar, with no comprehensive date export. The original caps were 160 arXiv, 100 OpenReview, 20 GitHub results per query. The new cap was 80, with all reported rows returned. There is noise, particularly in OpenReview. The [citation log](.phase1/citation-log.csv) records gaps. Citation counts are from distinct indexes and cannot be added. Claims of absence would be particularly weak for theses, code, non-English papers, proceedings variants and recent revisions.

## M · A shared projection across quadratic outputs

The target is the **positive weighted residual for all branch dimensions**, with recovery up to a gap, for one bias-free Mu-Layer on rotated Gaussian pair products. Separate outputs or an isometric embedding and sufficient hidden width are essential.

| Closest work | What it already gives | Difference from M |
|---|---|---|
| [Cheng et al., MONet](https://arxiv.org/abs/2401.17992v1), full, Eq. 1, Prop. 1, Table 9 | The exact compressed product, monomial expansion and empirical shrinkage sweep. | Presence of each term leaves freedom to assign distinct simultaneous output coefficients unresolved. M minimizes over dense choices of the shared projection. |
| [From independent sets and vertex colorings to isotropic spaces](https://arxiv.org/abs/1904.03950v2), targeted, Thm. 3 | Maximum independent set equals maximum common isotropic dimension for alternating edge matrices. | A symmetric product vanishes identically on a subspace only if one factor vanishes there. This makes M's zero case even easier. The proposed quantitative cost uses symmetric residuals and edge weights. |
| [Geometry and Optimization of Shallow Polynomial Networks](https://arxiv.org/abs/2501.06074), targeted, Thms. 35–36 | Gaussian best-rank critical points for a symmetric target, including the same trace shift divided by r+2. | M requires one common leg across many indefinite forms. Independently truncating each output's spectrum overlooks this coupling. |
| [Algebraic Expressivity Certificates](https://arxiv.org/abs/2609.28500v1), targeted, §5 Prop. 13 | Exact spherical risk 1/6 for one identity target in three coordinates with a rank-two positive semidefinite fit. | This defeats priority for the general notion of an exact quadratic loss floor. M compares different graphs with identical individual ranks and spectra. |
| [Randomized Max-Vertex-Coverage Interdiction](https://arxiv.org/abs/2605.10526v2), targeted, Thm. 1 and rounding argument | Edge coverage with a budget and pipage rounding, even with matroid constraints. | Here coverage is the optimum itself. The Gaussian projection diagonal yields an admissible fractional vector with a separate nonnegative off-diagonal cost. Rounding is an existing tool. |

**Trail.** [MONet](https://arxiv.org/abs/2401.17992) has 65 references and 15 citing rows in the snapshot. Backward to [PDC](https://arxiv.org/abs/2104.07916) for degree coupling, forward to [Deep Tree Tensor Networks](https://arxiv.org/abs/2502.09928) for parameter sharing (abstract) and [Ta et al.](https://doi.org/10.1109/CVPR52734.2025.02267) for incremental adaptation (abstract and [README](https://github.com/nguyenanhduc121/security-preserving-incremental-learning), CVF PDF blocked). Scholar separately returned 28 citing results. September's certificate paper led back to the Gaussian theorem via ref. 8. [Wang's thesis](https://minds.wisc.edu/items/531bdb12-2f20-4a5f-bee6-a79d9aec6f24) studies tying across PolyNeXt depth (targeted, ch. 4 and discussion). [Bilinear MLPs](https://arxiv.org/abs/2410.08417), targeted, eigenanalysis and HOSVD, studies compression of learned interactions. [Projection DPPs](https://arxiv.org/abs/1207.6083), §2 and Lemma 2.7, already give the alternative fixed-size subset calculation. See also the [original code](https://github.com/ycheng-allen/Multilinear_Operator_Networks).

**Verdict.** Discard novelty for the threshold, the Gaussian trace correction, rounding and scalar loss floors. No prior work found in this screen for the combined weighted multi-output law with a recovery diagnostic. The derivation is short enough to be a corollary risk. [Counterexamples](analysis.md) rule out a distribution-free or output-independent claim.
