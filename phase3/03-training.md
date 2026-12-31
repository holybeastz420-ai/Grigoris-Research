# When alignment emerged and what it changed

**Decision at the end of the grid.** The [locked protocol](03-protocol.md) required a stable held-out effect on at least two tasks. **Zero of four passed.** Where alignment developed was task dependent. Starting closer to parallel often sped up fitting, but changing the training scale reversed that advantage. An alignment intervention cannot be recommended from these results.

## How to read the experiment

All 1,020 fits reached step 512 with finite losses, including 420 primary runs. Each model computes an ordinary linear readout of products $\phi(g^\top x)v^\top x$ with trainable, separate reads. The main comparison changes the starting absolute cosine from .2 to .8 with unit-length reads, the same data and the same initial constant prediction. We also varied the starting angle over the full range, ran independent starts and compared to shuffled labels. Width was 96 except for a 192-wide control. All settings used five paired seeds. The [precommitted details](03-protocol.md) cover training, preprocessing, sample counts and all controls.

### When did the rows move?

From independent random directions, mean absolute cosine was .202 initially in dimension 16. The null moved too. To measure a task-dependent change, for each network subtract the mean absolute cosine of all mismatched partners, take the change since initialization and subtract the same change with labels shuffled. The result is in cosine units. Columns give means and paired 95% intervals over seeds.

| Task | Bilinear | ReGLU | SwiGLU |
|---|---:|---:|---:|
| Energy of four coordinates | +.041 [.020, .062] | +.025 [.008, .041] | +.024 [.007, .041] |
| Pairwise interaction | −.010 [−.026, .006] | −.005 [−.017, .006] | −.008 [−.021, .006] |
| Mixed linear and interaction | −.004 [−.024, .017] | +.016 [.010, .022] | +.022 [.012, .031] |
| Handwritten digit parity | +.001 [−.014, .017] | +.013 [.005, .022] | +.023 [.006, .040] |

At step 32 all 12 mean differences were below .003 in magnitude. The energy difference grew later, reaching .018, .008 and .009 at step 128. The interaction differences passed through small positive values and ended slightly negative. On energy the final **unadjusted** means were .256, .242 and .245. Weighting by the size of the training-set output contribution raised those to .398, .378 and .408. A few active rows thus deserve attention, though activity and angle are jointly learned. Seven cells met the unadjusted drift screen. An additional Holm check over the 12 cells leaves only mixed ReGLU and mixed SwiGLU below .05. The remaining drift findings are suggestive.

![Time course and response to six controlled starting angles](figures/trajectories.png)

Most of the final angle still reflected the initial one. Across tasks and gates the .2 and .8 starts ended at .221 and .808. At 1, bilinear and ReGLU stayed at 1 by symmetry, while SwiGLU averaged .99904. None of those endpoint identities counts toward the verdict. The independent-start statistic in 16 dimensions cannot be directly compared with the 576–1,024 dimensional pretrained means.

### Does choosing the starting angle change learning?

Percentages below are reductions going from .2 to .8. Negative means .8 was worse. For each seed we took the mean log ratio across the three gates, then transformed the five-seed mean and paired $t_4$ interval back to percent. The train column uses the area under normalized train MSE. The matched column compares test MSE when each run first halves its initial training MSE. The last column keeps the budget fixed and rescales the high-angle learning rate by the ratio of initial centered feature energies.

| Task | Train area reduction | Test reduction at half train error | Test reduction at step 512 | Test reduction after calibration, step 512 |
|---|---:|---:|---:|---:|
| Energy | 21.9 [14.5, 28.7] | 7.6 [4.9, 10.3] | 20.5 [5.3, 33.2] | −0.5 [−7.0, 5.5] |
| Interaction | 6.0 [1.3, 10.5] | −2.6 [−6.6, 1.2] | −2.8 [−14.2, 7.5] | −27.3 [−45.7, −11.2] |
| Mixed | 15.6 [13.3, 17.8] | 2.9 [0.5, 5.3] | 3.6 [0.2, 7.0] | −3.1 [−6.7, 0.5] |
| Digits | 12.0 [7.3, 16.4] | 0.2 [−1.3, 1.7] | −2.9 [−6.7, 0.8] | −17.8 [−23.7, −12.2] |

All primary fits reached half error. Median step counts across the 15 gate-seed combinations at .2 and .8 were 143 and 99 for energy, 129 and 118 for interaction, 112 and 82 for mixed, 110 and 80 for digits. Of 1,020 total fits, 29 control runs missed the threshold (15 shuffled-label and 14 frozen). They remain in fixed-budget summaries. Matched comparisons require both crossings and all three gates for a pooled seed. The two unadjusted primary test intervals above zero have Holm-adjusted p values .088 and .127 across the four tasks.

![Paired reductions for fixed and calibrated step sizes](figures/training.png)

### What was learned and what could explain it?

- **Different components move differently.** On mixed regression, SwiGLU's test MSE for the odd component fell from .208 to .151 while the even error was .268 and .270. Bilinear had odd error .624 in both arms because its output is even. In energy regression the SwiGLU even error fell from .543 to .430 while its spurious odd error rose from .062 to .084. These component MSEs use the paired test distribution. The primary test score uses the original unpaired inputs.
- **Real images.** The primary digit accuracy changes in percentage points were 0.00 [−.43, .43] for bilinear, −.41 [−1.39, .57] for ReGLU and −.35 [−1.47, .77] for SwiGLU. No reliable gain in classification.
- **A scale tradeoff.** Initial centered feature energy averaged .645 vs 1.106 on synthetic inputs and .568 vs .939 on digits. Calibrating for this changed the four train-area gains to −22.6%, −47.3%, −26.8% and −18.7%. This calibration equates initial average tangent scale, while also slowing later hidden updates. The reversal shows sensitivity to parameterization and training budget. It does not prove all effects are explained by scale. The matched-error energy advantage remained about 7.6% with calibration.
- **A simpler account.** With both reads frozen throughout, the primary energy and mixed gains were still +16.9% and +8.5%. Learned alignment is unnecessary for those signs. With ordinary nonzero initial readouts, the corresponding estimates became −3.5% and +.4%. With Adam they were +8.4% and +5.2%, both intervals crossing zero. Doubling width gave +23.9% and +7.8%. The angle intervention changes feature geometry at initialization. Even a stable intervention effect would not by itself establish that subsequent cosine growth mediates generalization.
- **Scope.** These are small, single-block, centered regressions trained on CPU. The real-data result uses a single digit corpus and overlapping splits. Gates are compared within the same optimizer budget without a search for their best achievable accuracy. No language-model training effect, universal convergence, or optimal angle follows.

[Raw runs](results/fits.csv) · [loss every step](results/losses.csv.gz) · [snapshots](results/traces.csv.gz) · [levels and intervals](results/levels.csv) · [paired estimates](results/contrasts.csv) · [seed contrasts](results/contrast_seeds.csv) · [drift](results/drift.csv) · [digit accuracy](results/digits_accuracy.csv) · [decision table](results/decisions.csv).
