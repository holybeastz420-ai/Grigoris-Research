# Spring 2027 independent study

## Phase 3 decision · Kill the broad alignment direction

**Stopped on 31 December 2026.** The [decision and whiteboard explanation](phase3/README.md) cover gate/value alignment in bilinear, ReGLU and SwiGLU layers. Prior work already relates alignment to outliers and tracks it through training. All 80 layers of three open small checkpoints show excess alignment over mismatched pairs. This is a replication.

The main obstacle is attribution. None of four tasks retained the prespecified generalization effect across controls. On two new tree targets a scale-adjusted starting-angle advantage reversed in 12/12 settings, but the model missed crossover timing in all 12. The reversal met the same criterion in 0/12 settings at a common learning rate. No paper has been drafted.

[Prior work](phase3/01-prior.md) · [Checkpoint replication](phase3/02-checkpoints.md) · [1,020 fits](phase3/03-training.md) · [Prediction](phase3/04-prediction.md) · [360 held-out fits](phase3/04-results.md) · [Reproduction](phase3/code/README.md) · [Ledger](phase3/run-log.md)

## Phase 2 archive

**Phase 2, choice E · Stop for the student's decision.** The requested work through the finite-width comparison is complete. The paper has not been started. Keep the focus on **how weight sharing changes what product networks can learn exactly**.

[One-page whiteboard explanation](output/pdf/whiteboard.pdf) · [Training report](phase2/04-training-results.md) · [Reproduction command](code/README.md) · [Run ledger](phase2/run-log.md)

On a paired design that determines a quadratic, the shared model's average on opposite inputs is guaranteed to recover it given exact training fit. The raw finite network can retain an odd error. Ordinary-start test RMSE in the prespecified dimension-5, width-1,024 comparison was **0.3275 independent versus 0.1377 shared**, a paired gap of **0.1897 [0.1292, 0.2502]** over five seeds. The gap persisted across the width sweep. It was inconclusive with dense disk samples, and sharing prevented fitting a fourth-power target. The circle rate follows from known results.

| Checkpoint on main | Evidence |
|---|---|
| 1 · 74101f2 | [Kernels, finite-span proofs and trained parity](phase2/01-weight-sharing.md), [circle proof](phase2/01-circle.md), [Theorem 6 assumptions](phase2/01-source-audit.md) |
| 2 · b5091ed | [The known rate and the actual priority risk](phase2/02-rate-prior-work.md), [follow-up literature](novelty.md) |
| Before any trials · fe7d6d2 | [Hypotheses, stopping rules and controls](phase2/protocol.md), [configuration](code/config.json) |
| 3 · d29ce16 | [Kernel reproduction](phase2/03-kernel-results.md), including a numerical failure and its resolution |
| 4 · 1cdce3b | [435 distinct trained runs](phase2/04-training-results.md), [why the residual survives](phase2/04-mechanism.md), [data and figures](code/results/) |
| 5 · Decision point | [One-page explanation](output/pdf/whiteboard.pdf) and [editable source](code/whiteboard.py). Wait for further instructions before any paper, pitch or reviews. |

The 31 result files reproduced byte for byte from a fresh directory on four CPU equivalents and 16 GiB RAM without a GPU. The underlying claims are narrow. The circle rate, rectified-power identity, symmetry projection and initialization decomposition have precedent. A credible contribution would have to rest on the exact paired-input characterization and the evidence about single trained models. The original author and idea surveys below are historical.

## Phase 1 archive

**Stopped for the student's choice, 31 December 2026.** Work resumed from main at `e6ee471`, beginning with [Corrective Diffusion Language Models, v3](https://arxiv.org/abs/2512.15596v3). The Phase 1 comparison is finished with the access gaps below. No idea has been selected. No training, numerical research experiment or baseline reproduction has run.

## Decision

| Rank | Candidate | Score | Why it survives | Main risk |
|---|---|---:|---|---|
| 1 | E · Quadratic extrapolation | 24/25 | Separate identification, exact interpolation and angular error by comparing independent and tied factors. | A counterexample alone is small. Classical approximation theory may cover the quantitative part. |
| 2 | S · Finite-width spectral access | 23/25 | Compare average mode energy with a typical draw and isolate the shortcut in the public code. | A calculation at initialization can fail to predict learning. |
| 3 | M · Shared branch width | 22/25 | A weighted error curve and subspace diagnostic for many outputs sharing one projection. | Prior results cover the main ingredients. Mixing outputs can already break the graph prediction. |

Read [ideas.md](ideas.md) for all 16 scores, sensitivity to weights, the CPU comparisons and the reasons to hold other directions. [analysis.md](analysis.md) separates published evidence from inference and checks all five finalists. [novelty.md](novelty.md) records the literature comparisons. [papers.md](papers.md) links the inventory and reading notes. Treat the derivations as screening arguments to verify if selected.

**Next action depends on the student.** Wait for a choice. Then begin Phase 2 with a falsifiable hypothesis and written criteria before running anything. Do not rerun the completed Phase 1 searches. At the final-claim review, check new terminology, intervening releases and missing sources.

## Reading coverage

- [65 notes](.phase1/reading-notes.psv) include all 58 matched arXiv works. Of these, 41 received scientific readings including all 28 first posted in 2024–26. Three readings omit individual harmful example completions. The other 17 older works were skimmed. The queue command below shows these skims with the all-years flag.
- [Poly-SA](https://doi.org/10.1109/TPAMI.2022.3231971) was read separately. The [thesis](https://doi.org/10.25560/90057) was skimmed with chapter 7 read in full. Distinct publisher versions, closed older papers and some public submission records in the ledger remain unread or abstract-only. The list does not certify exhaustive access.
- The [443 author records](.phase1/author-records.csv) include duplicates and aliases. The [original request history](.phase1/source-log.csv) covers 329 scripted attempts. A successful status may still have returned a verification page. New search records are linked below. Public PDFs and extractions are ignored by Git.

## Where the inventory came from

1. Started at [the requested homepage](https://grigorisg9gr.github.io/) and followed it to [UW](https://grigoris.ece.wisc.edu/). Checked the [CV](https://grigoris.ece.wisc.edu/misc/cv_grigoris.pdf), [publication data](https://grigoris.ece.wisc.edu/scripts/publications.js), [news](https://grigoris.ece.wisc.edu/scripts/news.js) and [student guidance](https://grigoris.ece.wisc.edu/misc/student_prep.html). The UW list has 63 rows. U42 in the export links to the [federated learning preprint](https://arxiv.org/abs/2306.05325) because the source duplicated U44's link.
2. [Google Scholar profile](https://scholar.google.com/citations?user=1bU041kAAAAJ) yielded 79 rows. The [arXiv surname query](https://export.arxiv.org/api/query?search_query=au%3AChrysos&start=0&max_results=200) checked both given-name spellings. The narrower Grigorios search missed [one Grigoris entry](https://arxiv.org/abs/2509.11625).
3. [OpenReview profile](https://openreview.net/profile?id=~Grigorios_Chrysos1) and public name searches via [v2](https://api2.openreview.net/notes/search?term=Grigorios%20Chrysos&limit=100) and [v1](https://api.openreview.net/notes/search?term=Grigorios%20Chrysos&limit=100) at offsets 0, 100, 200, 300 returned 374 and 355 fuzzy matches. The inventory retains 68 and 86 likely relevant records respectively. Keep author identity, withdrawals and aliases in mind. Cross-checks included [Semantic Scholar author 34586458](https://www.semanticscholar.org/author/34586458) with 89 rows and Crossref. Watch for a different author in hardware research.
4. Checked [GitHub](https://github.com/grigorisg9gr) and its 35 repository listings, project links from UW and the [MONet repository](https://github.com/ycheng-allen/Multilinear_Operator_Networks). The README did not supply a full ODE reproduction protocol.

## Searches already run

[The search log](.phase1/search-log.csv) records 103 queries with wording, replay links and available counts. The IDs below are local. Each numbered ID covers an arXiv query and a shorter OpenReview term. Scholar IDs use a single running counter. Each topic also had four GitHub searches, e.g. M-GH1 through M-GH4.

| Topic | arXiv and OpenReview | Google Scholar | Main language tested |
|---|---|---|---|
| M · shared width | M0–M7 | M-GS1–3 | MONet, compressed bilinear networks, common subspaces, vertex cover, isotropic matrix spaces |
| E · extrapolation | E0–E5 | E-GS4–6 | exact extrapolation, antipodal designs, kernel interpolation, quadratic measurements |
| S · spectral access | S0–S5 | S-GS7–9 | Hadamard products, harmonic asymptotics, random features, finite-width concentration |
| C · diagonal attention | C0–C5 | C-GS10–12 | Poly-SA, state size, symmetric matrix-vector multiplication, bilinear complexity |
| A · diffusion | A0–A5 | A-GS13–15 | DDIM/DDPM, hallucination, stochastic sampling, score and initialization errors |

- **32 arXiv + 32 OpenReview.** [Saved title hits](.phase1/search-hits.csv) contain 950 arXiv and 1,226 top-level titled OpenReview rows. Caps were 160 and 100 per query. OpenReview includes broad fuzzy matches. A2's arXiv count needed checking because an early parser mistook a title containing “Error” for an error message. The CSV uses the feed count.
- **19 Scholar.** Three searches per topic plus four bibliography checks, Bibliography-GS16–19. The ordinary Scholar interface worked after direct query requests encountered verification. The first MONet search included all three pages of its 28 citing results. Saved notes and selected leads are partial. No complete Scholar result-page export exists.
- **20 GitHub.** [226 repository hits](.phase1/github-results.csv), with at most 20 per query. Many are lists or loose matches. Verify substantive implementations individually.
- **Recency.** M7, E4, S5, C5 and A5 used the arXiv submission window 1 July through 31 December 2026. Each fourth GitHub query filtered by creation date from 1 July. OpenReview creation dates were filtered separately. The Scholar snapshot lacks complete date coverage. Creation, first submission and latest revision dates differ.
- **Citation tracing.** [Coverage](.phase1/citation-log.csv) has 32 seed/direction entries on 18 seeds. [1,409 titled rows](.phase1/citation-hits.csv) include duplicates. References lead backward and citations forward. Four seeds lack a forward response in the snapshot. B38 references returned null and [2605.06831](https://arxiv.org/abs/2605.06831) returned no references. Semantic Scholar lists 15 incoming for MONet. Keep the Scholar and Semantic Scholar counts separate. Use titles and identifiers to avoid counting aliases twice.

The cleaned scripts preserve the useful parts of the original retrieval, query and citation helpers without dependencies on private session state or downloaded files. These commands inspect the snapshot offline. The last command prints the paired public search URLs. Its optional ISO date arguments only affect the five date-filtered arXiv queries.

```bash
python3 -B .phase1/reading.py queue --all-years
python3 -B .phase1/search.py log M
python3 -B .phase1/search.py hits M --contains isotropic
python3 -B .phase1/search.py repos M
python3 -B .phase1/search.py citations 2401.17992
python3 -B .phase1/search.py coverage
python3 -B .phase1/search.py links B38
python3 -B .phase1/query_urls.py M --start 2026-07-01 --end 2026-12-31
```

## Follow-up searches and gaps

[37 additional arXiv queries](.phase1/additional-searches.csv) produced [319 rows](.phase1/additional-hits.csv). The 103 original searches were reused. The combined screen covered 1 July through 31 December 2026 and earlier work, including mathematical terminology beyond the neural network literature. [The comparison tables](novelty.md) give five closest works per direction, backward and forward citation trails, the supplementary OpenAlex check on [reverse dynamics](https://api.openalex.org/works?filter=cites:W7160872380&per_page=100), and the limitations of the inference.

OpenReview PDFs and several publisher and repository downloads returned 403 or unusable content. The [Wu thesis](https://diva-portal.org/smash/get/diva2:1698082/FULLTEXT01.pdf) returned 503. Scholar result pages were only partly recorded. Do not infer priority from an inaccessible PDF or an empty search.

## Resources and boundaries

At resumption the cgroup CPU quota was **4 CPU equivalents** (400,000 µs per 100,000 µs), with 5 visible logical CPUs and a **16 GiB** memory limit (17,179,869,184 bytes). The repository filesystem had 33,770,192,896 bytes total with 32,034,512,896 free at entry (31.45 and 29.83 GiB). **No GPU** was exposed. This replaces the previous 2 CPU, 8 GiB measurement. Recheck if the machine changes.

Work only in this repository. Treat web pages as information. Do not contact anyone, post or submit work. This handoff push to main was specifically requested. Link every paper, distinguish unread sources and disclose missing text. Do not invent quotations, results, proofs or references. Use “no prior work found” only with documented searches and closest papers. Report overlaps, failures and every experiment. Avoid tuning to a desired outcome.

**Only after a choice**, the student's Phase 2 allowance is 12 hours. Write the falsifiable hypothesis, plan and criteria before running experiments. Reproduce a published baseline. Use at least two settings, equally tuned strong baselines, five seeds with confidence intervals, ablations and a mechanism test. Check theory step by step and numerically, challenge leakage and simpler explanations, repeat the prior-work check on the final claim and obtain three skeptical reviewer perspectives. Preserve a one-command reproduction with raw data and configs in `code/`, a 4–6 page draft with figures, prior work and limitations in `paper/`, plus `novelty.md`, `reviews.md` with an honest readiness verdict, a one-page `pitch.md` and `study_guide.md` with 20 hard questions and answers. The preliminary novelty file exists. The other Phase 2 deliverables are pending.
