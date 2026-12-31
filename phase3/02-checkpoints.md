# Pretrained SwiGLU layers show a small preference for the correct partner

**All 80 layers exceeded their own mismatch baseline.** In effective coordinates the mean absolute cosine was 2.69–3.00 times chance. Most pairs remained close to perpendicular. Of 229,376 pairs, 1,472 (0.642%) exceeded 0.5 and just **four** exceeded 0.9. This replicates an existing observation [with explicit controls](01-prior.md). It cannot show the direction of training causality.

![Mean paired and mismatched cosine by layer in three base checkpoints](figures/checkpoints.png)

## Effective reads after folding RMSNorm gains

Each model link identifies the exact revision. The precommitted [protocol](02-protocol.md) required at least 0.02 excess in a model and a positive difference in at least three quarters of its layers. All three passed both conditions. No zero rows were skipped. Layer numbers in the graph start at 1. The CSV indices start at 0.

| Checkpoint | Rows | Matched mean | Median | 99th percentile | Isotropic | Every mismatch | Strength-matched mismatch | Excess |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/tree/93efa2f097d58c2a74874c7e644dbc9b0cee75a2) | 46,080 | .10460 | .07364 | .48089 | .03326 | .03891 | .03978 | +.06569 |
| [Pleias-350M-Preview](https://huggingface.co/PleIAs/Pleias-350m-Preview/tree/f175e52d0411f2c5273b5de549ddc98ce7f3f5d6) | 66,560 | .07879 | .04885 | .45899 | .02494 | .02838 | .02894 | +.05042 |
| [Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B/tree/060db6499f32faf8b98477b0a26969ef7d8b9987) | 116,736 | .09358 | .07107 | .42262 | .02666 | .03117 | .03197 | +.06241 |

Each layer's all-mismatch mean uses the other $m-1$ values for every gate. This controls for the preferred directions of the weight clouds. The strength control shuffles within 16 groups of similar $\|v\|\|a\|$, invariant under reciprocal value/write scaling. The 199 uniform random derangements per layer give central 95% ranges **for the shuffled model mean** of [.03860, .03920], [.02823, .02852] and [.03104, .03132] respectively. These are conditional reference ranges. They give no confidence interval for the population of language models. The smallest and largest layer excesses were .0214–.1146, .0172–.0876 and .0252–.0933. Depth profiles are nonmonotone. Depth cannot serve as a training clock.

## Symmetry and coordinate checks

| Checkpoint | Stored mean absolute | Stored mismatch | Stored signed mean | Folded signed mean | Folded fraction above .5 | Folded count above .9 |
|---|---:|---:|---:|---:|---:|---:|
| SmolLM2 | .09646 | .03606 | −.000893 | −.000765 | .866% | 1 |
| Pleias | .07824 | .02771 | −.000009 | −.000103 | .700% | 3 |
| Qwen2.5 | .08279 | .02810 | +.000595 | +.000883 | .520% | 0 |

For each nonzero value row $v$ with output column $a$, the substitution $(v,a)\mapsto(cv,a/c)$ leaves $a\,\mathrm{SiLU}(g^\top x)v^\top x$ identical. Taking $c<0$ flips the signed cosine. In fact we could choose the signs to make *every* cosine nonnegative. Under the sign/scale probe the largest absolute-cosine change was below $1.6\times10^{-15}$ and maximum relative output error below $1.4\times10^{-15}$. We did not rescale the SiLU gate. Applying the RMSNorm gain to both reads changes the coordinates and the numbers, with the same qualitative conclusion. No inference here about alignment on the distribution of token activations, which would also depend on covariance.

[Model summaries](results/checkpoint_models.csv) · [layers](results/checkpoint_layers.csv) · [signed row scores](results/checkpoint_rows.csv.gz) · [histograms](results/checkpoint_histogram.csv) · [random draws](results/checkpoint_null.csv) · [measurement code](code/checkpoints.py) · [independent checks](code/verify_checkpoints.py).
