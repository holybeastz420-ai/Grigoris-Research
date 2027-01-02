# Why the middle dot went from zero to about 70%

[One-page PDF](WHY_POSITION.pdf) · [Run log](RUN_LOG.md) · [Derivation and trajectory](MECHANISM.md)

**The same 6,000 training images and the same judge gave 0/160 for the pilot and 418/600 (69.7%) for a scaled version of the released method.** That rules out image size or scoring as the whole explanation. The [published 78% ± 8.7%](https://arxiv.org/pdf/2405.19201v2) used a different 64 × 64 geometry, ten classifiers and a wider center test. Our [16 × 16 comparison](results/bridge.csv) used one DDPM, three classifiers (54%, 70%, 85%) and 200 shared noise histories. Unguided, it scored 0/200.

**The pilot can change the odds without moving the dot.** Call the predicted clean images under left and right labels $A$ and $B$. With exact conditional means and posterior left probability $p$, the unconditional prediction is $U=pA+(1-p)B$. At weight two the pilot returns $A+B-U=(1-p)A+pB$. Every training image is black in both central columns. This weighted average cannot draw a centered dot there. The [exact empirical sampler](results/conflict/exact_position_0.csv) gave 160 endpoints. The learned network can violate that identity. In [fit 0](MECHANISM.md) light spread out so much that 139/160 images had no detected object. [Fit 1](results/pilot_controls.csv) had just 12 such misses but only one middle. Both fits drew 160/160 valid unguided dots and over 93% guided middle lengths.

**The paper's noisy classifier adds a spatial gradient to the reverse update.** It rewards a tie. A center dot, two dots or a blank can all give one. Holding the DDPM sampler and noise fixed, keeping the pilot's internal rule still gave 0/100. The external guide mattered most at high strength. Compare the strict position percentages below.

| Denoiser | Pilot guide, λ = 3 | Paper guide, λ = 3 | Pilot guide, λ = 30 | Paper guide, λ = 30 |
|---|---:|---:|---:|---:|
| Pilot | 0% | 2.7% | 26% | 78.7% |
| Paper | 1% | 7.7% | 12% | 72.7% |

[First 100 noise histories](results/swaps/summary.csv) per classifier, with three paper classifier fits or one pilot ensemble. **All λ = 30 cells failed the length control.** Across the full scaled run only 42/600 bars passed as middles. At λ = 3 even the paper pairing's length validity fell from 212 to 193 of 300 on the [fresh half](results/swaps_check/summary.csv), below the 70% cutoff.

**Exact shift symmetry is unnecessary.** The [released U-Net](SOURCE_AUDIT.md) lacks it, and adding x coordinates changed 69.7% to 70.5%. An exactly cyclic model gave 44/160 with internal guidance versus 42/160 unguided, consistent with random placement. It passed length only after recentering. [No single swap](results/swap_effects.csv) established a ≥20-point gain with both controls passing. The best-supported explanation is strong, classifier-dependent steering on this particular task. The data leave its underlying mechanism partly unresolved.

The [PDF script](position_page.py) uses the archived first eight frames from each procedure. Run `python gap/position_page.py` from the repository root.
