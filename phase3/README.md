# When do the two factors in a gated layer align?

**Verdict — kill the broad direction.** The strongest reason to reject it is that the experiments do not isolate learned alignment as the cause of generalization. At a common step size, high initial alignment often gave a faster start. Adjusting for initial feature scale reversed the speed advantage. **Zero of four tasks** passed the held-out robustness criteria set before training. The best positive finding is a conditional change in learning speed with a failed prediction of its timing.

![Fixed-rate and scale-adjusted training and generalization comparisons](figures/training.png)

## What the evidence supports

| Question | Finding |
|---|---|
| Was the observation open? | [Gerstner et al.](https://arxiv.org/pdf/2609.18612v1) already examine the angle in pretrained models, [Fishman et al.](https://arxiv.org/pdf/2409.12517v2) examine outlier trajectories, and [Dong et al.](https://arxiv.org/pdf/2602.02047v1) track mean absolute alignment in pretraining. [The search](01-prior.md) leaves a narrower controlled intervention and prediction. |
| How large is alignment? | In three [open checkpoints](02-checkpoints.md), mean absolute cosine was .105 vs .039 for SmolLM2, .079 vs .028 for Pleias, and .094 vs .031 for Qwen2.5. The comparison shuffles partners within layer. All 80 layers beat chance. Only four of 229,376 pairs exceeded .9 after folding RMSNorm gains. |
| When did extra alignment develop? | Starting independently, all three gates developed more alignment on energy regression than with shuffled labels. The difference grew mainly after the first few dozen updates. ReGLU and SwiGLU also did so on the mixed and digit tasks. There was no reliable extra alignment on pure interactions. Only the two mixed-task results passed an exploratory correction across 12 drift comparisons. |
| What changed when we intervened? | In [1,020 fits](03-training.md) across five paired seeds, the .8 vs .2 start reduced training loss area by 6–22% at a common learning rate. The two test improvements disappeared after scale adjustment. Both could be obtained with the hidden reads frozen. Digit accuracy showed no clear benefit. |
| Did the theory predict anything new on fresh data? | [A two-rate calculation](04-prediction.md) predicted an early advantage and late disadvantage on tree quadratics with scale-adjusted rates. [All 60 paired comparisons with trainable reads](04-results.md) showed those signs, representing 12 settings and five paired seeds. **0/12 settings** met the 25% timing tolerance. At a common rate, **0/12** met the reversal criterion. |

The control that matters most is simple. Holding the .9 start fixed, the two learning-rate choices ended at .90371 and .90388 mean absolute cosine. Their late test MSEs were .04764 and .01239. A nearly identical final angle is compatible with very different errors. The controlled comparison changes a joint initialization law. Its effects cannot be assigned to one scalar measured later.

## Explaining it at a whiteboard

Write a neuron's output as $a\,\phi(g^\top x)v^\top x$. Flipping $v$ and $a$ together leaves the output unchanged, so measure **absolute** cosine. For a bilinear gate, perpendicular reads can compute $x_1x_2$. Parallel reads can compute $x_1^2$. A network with many freely trainable rows has both options. Neither starting choice forces a test advantage.

The [gradient calculation](03-why-alignment.md) separates two training signals. A cross-term can move the output weight while opposite changes along the two read directions cancel in the angle. The [stationarity check](01-stationarity.md) gives a concrete case where even highly saturated gates can stay perpendicular.

For the held-out test, split a quadratic into total input energy and a contrast between directions. After matching average feature scale, a higher starting cosine helps the energy component first. The contrast can become slower and dominate the remaining error later. The [predicted switch](figures/trees.png) occurred earlier than the fixed-feature calculation said. That result is specific to the chosen normalization and targets.

## What remains unresolved

The studies leave open whether changing alignment *during* training, independently of feature scale, optimization time and the rest of the representation, changes generalization. They also leave open how to predict the timing with moving features and whether any such mechanism controls language-model behavior. Static weights give no training trajectories. The small models here are single blocks, and all inference rests on five seeds. These limits and the [priority risks](04-priority.md) make the case too weak to proceed.

[Rebuild everything](code/README.md) · [Run ledger](run-log.md) · [Data and summaries](results/) · [Search terms and status](search/queries.csv) · [Forecast search](search/prediction-queries.csv)

## Checkpoints on main

| Commit | Scope |
|---|---|
| aeb7194 | Four starting papers, additional prior work and stationary equations |
| e8218d2 → 995a12d | Checkpoint protocol and measurements |
| 1c92897 → c8a6fb3 | Four-task protocol and training grid |
| 3597f88 → afc8e32 | Quantitative prediction, fresh test and controls |

Stopped at the Phase 3 decision. No paper, outreach or submission.
