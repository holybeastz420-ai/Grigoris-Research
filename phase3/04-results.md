# A real reversal, at the wrong time

**The qualitative prediction passed. The timing prediction failed.** After matching initial average feature scale, the more aligned start (.9 vs .5 absolute cosine) had lower test MSE early and higher test MSE late in **all 60 paired comparisons** with both factors trainable. All 12 combinations of gate, dimension and tree passed the four-of-five rule. Crossings were **28–57% earlier** than forecast, with a median of 44% earlier. None met the 25% timing tolerance.

[Forecast frozen before the new settings](04-prediction.md) · [locked test](04-protocol.md) · [prior work](04-priority.md). All 360 fits used new seeds, dimensions, graphs, widths and data. No choices were refit after scoring. The 60 contrasts share five seeds, so they are not 60 independent replications.

![Observed high minus low test error on path and star tasks compared with the population forecast](figures/trees.png)

## Scoring the predicted change in ranking

Each entry is mean test MSE at the high start minus mean test MSE at the low start. Negative favors .9. Early and late updates were fixed separately by the predicted time for each gate and dimension. For each seed first average the 12 paired differences. Intervals are paired 95% Student intervals across those five seed averages.

| Read weights | Step sizes | Early difference | Late difference | Reversals by setting | Pairs with both signs |
|---|---|---:|---:|---:|---:|
| Trained | Normalized | −.05422 [−.05790, −.05054] | +.03157 [.02821, .03494] | **12/12** | 60/60 |
| Trained | Common | −.18403 [−.18871, −.17935] | −.00367 [−.00473, −.00262] | **0/12** | 2/60 |
| Frozen | Normalized | −.07028 [−.07329, −.06726] | +.00887 [.00429, .01345] | 8/12 | 46/60 |
| Frozen | Common | −.18278 [−.18749, −.17807] | −.05507 [−.05925, −.05088] | 0/12 | 0/60 |

The common-rate control with trainable reads had one tiny positive mean late gap, +.000013 on the 12D SwiGLU path. Only two of five pairs changed sign there. The prespecified criterion required at least 9/12 normalized and at most 3/12 common-rate settings, all gates and both trees represented, and opposite pooled intervals. The fully trained networks cleared all conditions. The frozen comparison missed the 9/12 count.

## Timing was systematically wrong

The target combines node energies and edge products. The prediction used only the trace and traceless fractions and the two initialization laws. Observations below interpolate the first upward zero after the early checkpoint that stayed nonnegative until the final checkpoint. A dash means it never did. Times are in updates.

| Dimension | Gate | Predicted | Free path | Free star | Frozen path | Frozen star |
|---:|---|---:|---:|---:|---:|---:|
| 8 | Bilinear | 32.0 | 22.9 | 22.3 | — | 49.5 |
| 8 | ReGLU | 44.8 | 26.2 | 24.8 | 64.6 | 60.3 |
| 8 | SwiGLU | 29.8 | 17.8 | 16.9 | 37.7 | 36.3 |
| 12 | Bilinear | 52.3 | 31.8 | 26.5 | — | 54.3 |
| 12 | ReGLU | 72.4 | 38.1 | 31.3 | 111.3 | 78.9 |
| 12 | SwiGLU | 48.7 | 26.2 | 21.7 | 64.0 | 49.6 |

All six path/star pairs with trainable reads differed by less than one quarter of the forecast time. However, the star crossed earlier in every pair. The criterion is tolerance, not evidence of equality. Zero of 12 fully trained settings and only three of 12 frozen settings achieved both qualifying reversal and accurate timing. The population model assumes fixed features, infinitely many rows and perfect averaging. In the finite frozen comparison, the 10 observed crossings came *later* than forecast. Freeing the reads shifted the crossings earlier than forecast. No time correction was fitted.

## Why this cannot rescue the broader claim

**The normalized experiment changes the learning rate along with the initialization.** It fixes the average initial readout-kernel diagonal times step size. The high arm's rate is about 69%, 62% or 61% of the low rate for bilinear, ReGLU or SwiGLU respectively. That scalar also multiplies hidden updates. A common rate removes the systematic reversal. With both reads frozen the same pattern can still occur.

In an additional descriptive check of the [already recorded endpoints](results/tree_endpoints.csv), the train MSE difference changed from −.05047 to +.02783 alongside the test change from −.05422 to +.03157. Most of the late test difference was already visible on training inputs. The two high-alignment variants ended at nearly identical mean absolute cosines (.90371 with normalization, .90388 without), yet their late test MSEs were .04764 and .01239. This is evidence about how initialization interacts with optimization time. It cannot identify learned cosine as the cause of a generalization improvement.

[Per-setting estimates and intervals](results/tree_cells.csv) · [seed contrasts](results/tree_seeds.csv) · [aggregates](results/tree_aggregate.csv) · [topology comparison](results/tree_topology.csv) · [all fits](results/tree_fits.csv) · [snapshots](results/tree_traces.csv.gz) · [loss every step](results/tree_losses.csv.gz).
