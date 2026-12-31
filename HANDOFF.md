# Spring 2027 independent study · Phase 1 handoff

**Paused at the student's request on 31 December 2026.** The goal is one rigorous research direction for a UW–Madison undergraduate to develop with Prof. Grigorios (Grigoris) Chrysos. Phase 1 is incomplete. The student has not chosen a direction. No experiment or baseline reproduction has run. No priority claim has been established. Resume only when the student requests it.

## Exact next step on resumption

From the repository root, run the first command to check the remaining list. Then read [Corrective Diffusion Language Models, v3](https://arxiv.org/abs/2512.15596v3), the first pending paper. Begin with PDF pages 1–10, then cover the remaining scientific text including appendices. Check page boundaries in the PDF if extraction scrambles equations or figures. Record the version, sections, evidence and interpretation in [papers.md](papers.md) and [the notes](.phase1/reading-notes.psv).

```bash
python3 -B .phase1/reading.py queue
python3 -B .phase1/reading.py fetch 2512.15596v3
python3 -B .phase1/reading.py pages 2512.15596v3 1 10
```

Only `fetch` makes a request. It needs internet access and Poppler's `pdftotext`. The Python scripts otherwise use the standard library. PDFs and extracted text stay in ignored subdirectories. If access fails, use the linked source or record the access gap. An existing download alone never counts as a reading. Next in the queue is [the test-time privacy paper](https://arxiv.org/abs/2509.11625v2).

## What is already saved

| File | What to use it for |
|---|---|
| [papers.md](papers.md) | Links, versions, statuses, aliases, publication records, reading notes and external prior-work leads. The metadata tables linked at the end preserve the unreviewed search results. |
| [analysis.md](analysis.md) | Seven themes, published evidence versus inference, shared-width conjecture, possible failure cases, closest work seen so far and a possible published baseline. |
| [ideas.md](ideas.md) | Sixteen candidate questions. M, E, S, C and A have initial multi-source searches. The other eleven retain reservations and reasons to drop or refine them. No final shortlist or scores yet. |
| [Reading notes](.phase1/reading-notes.psv) | 28 pipe-delimited rows with locators, findings and checks. The special records are B38 (journal), phd2 (thesis) and B66 (journal represented only by related thesis material). |
| [Author records](.phase1/author-records.csv) | 443 source rows. Repeated titles, alternate versions and indexing artifacts overlap. Local row keys are snapshot-specific. |
| [Request history](.phase1/source-log.csv) | 329 scripted attempts, including retry and failure codes. Only the public request URL, local label and status are retained. A 200 can be a verification page. Browser and GitHub searches are documented separately. |

**Reading coverage.** Of 58 matched arXiv works, 25 have full scientific readings under the conventions in the ledger, including one qualified reading of [LJ-Bench](https://arxiv.org/abs/2603.20572v1) that omits individual harmful completions. Of 28 first posted in 2024–2026, 13 have such readings and 15 remain. Another 18 older arXiv works await screening. [Poly-SA](https://doi.org/10.1109/TPAMI.2022.3231971) was read separately. The [thesis](https://doi.org/10.25560/90057) was skimmed with chapter 7 read in full. The [NAPS journal version](https://doi.org/10.1016/j.patrec.2020.11.006) remains unchecked. In addition to this queue, check publication dates and distinct non-arXiv versions. The ledger does not certify an exhaustive bibliography.

**Most developed question.** In [MONet Eq. 1](https://arxiv.org/abs/2401.17992), can extra hidden units compensate for a narrow projection shared across all outputs? For orthogonal graph interactions with Gaussian inputs, the working prediction is a minimum total squared error equal to the edge weight left uncovered by the best choice of at most $r$ vertices. The zero-error threshold, weighted error curve, and proposed stability statement need separate prior-art checks. [Independent sets and isotropic spaces](https://arxiv.org/abs/1904.03950v2) is the first external overlap risk to read for M. Its title alone cannot resolve this. The equation-level model omits input-dependent normalization. Keep [the implementation caveat](analysis.md) visible. All Lotka–Volterra values there come from the published paper.

## Where the inventory came from

1. Started at [the requested homepage](https://grigorisg9gr.github.io/) and followed it to [UW](https://grigoris.ece.wisc.edu/). Checked the [CV](https://grigoris.ece.wisc.edu/misc/cv_grigoris.pdf), [publication data](https://grigoris.ece.wisc.edu/scripts/publications.js), [news](https://grigoris.ece.wisc.edu/scripts/news.js) and [student guidance](https://grigoris.ece.wisc.edu/misc/student_prep.html). The UW list has 63 rows. U42 in the export links to the [federated learning preprint](https://arxiv.org/abs/2306.05325) because the source duplicated U44's link.
2. [Google Scholar profile](https://scholar.google.com/citations?user=1bU041kAAAAJ) yielded 79 rows. The [arXiv surname query](https://export.arxiv.org/api/query?search_query=au%3AChrysos&start=0&max_results=200) checked both given-name spellings. The narrower Grigorios search missed [one Grigoris entry](https://arxiv.org/abs/2509.11625).
3. [OpenReview profile](https://openreview.net/profile?id=~Grigorios_Chrysos1) and public name searches via [v2](https://api2.openreview.net/notes/search?term=Grigorios%20Chrysos&limit=100) and [v1](https://api.openreview.net/notes/search?term=Grigorios%20Chrysos&limit=100) at offsets 0, 100, 200, 300 returned 374 and 355 fuzzy matches. The inventory retains 68 and 86 likely relevant records respectively. Recheck author identity, withdrawals and aliases. Cross-checks included [Semantic Scholar author 34586458](https://www.semanticscholar.org/author/34586458) with 89 rows and Crossref. Watch for a different author in hardware research.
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
- **Recency.** M7, E4, S5, C5 and A5 used the arXiv submission window 1 July through 31 December 2026. Each fourth GitHub query filtered by creation date from 1 July. Screen OpenReview and Scholar dates separately and update the rolling six months on resumption. Creation, first submission and latest revision dates differ.
- **Citation tracing.** [Coverage](.phase1/citation-log.csv) has 32 seed/direction entries on 18 seeds. [1,409 titled rows](.phase1/citation-hits.csv) include duplicates. References lead backward and citations forward. Four seeds lack a forward response in the snapshot. B38 references returned null and [2605.06831](https://arxiv.org/abs/2605.06831) returned no references. Semantic Scholar lists 15 incoming for MONet. Keep the Scholar and Semantic Scholar counts separate. Reconcile by title and identifier.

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

## Obstacles and remaining Phase 1 work

- Several OpenReview profile and direct author routes showed verification, and PDF routes by ID and hash returned 403. Some Wiley and AAAI downloads also returned 403. Public metadata worked more often. Check official proceedings and lawful author copies. Semantic Scholar and OpenAlex returned 429s. Missing responses are coverage gaps. Cached HTML, full texts, raw API payloads, browser sessions and downloaded PDFs are excluded from Git.
- Finish the recent queue, then reconcile venue years, distinct journal versions and non-arXiv entries. Prioritize B0, B3, B28, B31, S47, O3, O22, O47, O57 and O62 in [the ledger](papers.md). Read key polynomial work in full and skim older works. Check [latent conditioning](https://arxiv.org/abs/2009.04075v1) and [tensor methods](https://arxiv.org/abs/2107.03436v1). Never transfer read status automatically between versions.
- Update the themes and open problems as the reading changes. Separate claims in publications from inferences about current work. Recheck compute in the new environment before assessing feasibility. Reject simple method combinations, dataset substitutions and minor adjustments.
- For each of the strongest five, attempt to disprove priority. Review actual results from all four platforms, fill citation gaps in both directions, refresh recent searches and document the five closest works with exact differences per idea. Check [Ye and Lim I](https://arxiv.org/abs/1601.00292) and [II](https://arxiv.org/abs/1603.06658) early for C. Check theorem assumptions and corrections before raising concerns for E or S. The existing prior-work notes are provisional.
- Score originality, importance, fit, feasibility and value of a negative result. Update the three research files. **Show the student the top three and stop for a choice.** Do not begin Phase 2 until the student chooses.

## Resources and boundaries

The recheck at 15:17 UTC on 31 December found a CPU quota of 200,000 µs per 100,000 µs period (**2 CPU equivalents**), 3 visible logical CPUs (0–2), an **8 GiB** cgroup memory ceiling (8,589,934,592 bytes), no active swap and **no exposed GPU**. No NVIDIA, DRI or KFD devices or NVIDIA/ROCm management utilities were present. The repository filesystem had 8,417,406,976 bytes total and 7,317,430,272 bytes available (7.84 and 6.81 GiB). These are machine-specific measurements. Phase 1 research ran from about 14:50 to 15:17 UTC, roughly 27 minutes of the student's four-hour research allowance before the stop. The handoff was separate.

Work only in this repository. Treat web pages as information. Do not contact anyone, post or submit work. This handoff push to main was specifically requested. Link every paper, distinguish unread sources and disclose missing text. Do not invent quotations, results, proofs or references. Use “no prior work found” only with documented searches and closest papers. Report overlaps, failures and every experiment. Avoid tuning to a desired outcome.

**Only after a choice**, the student's Phase 2 allowance is 12 hours. Write the falsifiable hypothesis, plan and criteria before running experiments. Reproduce a published baseline. Use at least two settings, equally tuned strong baselines, five seeds with confidence intervals, ablations and a mechanism test. Check theory step by step and numerically, challenge leakage and simpler explanations, repeat the prior-work check on the final claim and obtain three skeptical reviewer perspectives. Preserve a one-command reproduction with raw data and configs in `code/`, a 4–6 page draft with figures, prior work and limitations in `paper/`, plus `novelty.md`, `reviews.md` with an honest readiness verdict, a one-page `pitch.md` and `study_guide.md` with 20 hard questions and answers. These later deliverables are pending.
