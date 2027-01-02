# A tied classifier and a physical midpoint

[Position explanation](../WHY_POSITION.pdf) · [Prior work](PRIOR_WORK.md) · [Fixed protocol](PROTOCOL.md) · [Inputs](input/)

The pilot and the five supplemental files are separate inputs. The supplemental files arrived individually and are stored byte-for-byte with [checksums](input/SHA256SUMS). Their predictions and claimed outcomes are source material. This study tests them independently.

## Reproduce the six-attribute comparison

From the repository root, activate a fresh Python 3.12 environment, run `bash gap/setup.sh` once as described in [the environment setup](../REPRODUCE.md), then run

```bash
bash gap/halfway/repeat.sh
```

This trains every missing fit, samples and scores it, runs the damage and reward checks and rebuilds the tables. Default parallelism is four single-thread CPU processes. Set `WORKERS=1` for serial execution. It can take hours. A fresh clone avoids reusing checkpoints. The script directs new measurements to `tmp/gap/halfway-replication/dev` and the new galleries to `tmp/gap/figures`. Checkpoints stay under `tmp/gap/ck`. The source training loop also writes histories to `gap/results/bridge_*` (shared seed-zero fits) and `gap/results/halfway_source`. The orientation adapter flips both coordinates together in training to preserve the positive-slope family. Other source settings match [the scaled implementation](../BRIDGE_PLAN.md).

To re-score the committed outputs **without training or accessing the source repository**, use the following commands after installing the Python packages. The output directory defaults to the archived tables in this mode.

```bash
source gap/env.sh
export PYTHONPATH="$PWD/gap"
python -m halfway.batch dev score
python -m halfway.tables dev
python -m halfway.gallery dev
```

The archived runs used this same default output path for the measured data. The only separate output path in `repeat.sh` keeps a fresh replication distinct. One job covers one sampler, attribute and denoiser seed. A run with interrupted sampling reuses complete arrays and redraws interrupted arrays at the original seed. The source training loop can resume full intermediate optimizer checkpoints. Other incomplete fits restart with their fixed seed. Checkpoint hashes in the fit manifests document the weights actually used. Binary serialization and numerical outcomes can differ across machines.

## Reading the evidence

* [Pilot inputs and pilot code](../pilot.py) check the original archive. [Additional inputs](protocol.py) check every supplied file. [Training](learn.py) calls the uploaded routines and the released U-Net and diffusion loss. [Sampling](sample.py) calls the original pilot function and the authors' classifier-gradient implementation.
* [Measurement](measure.py) takes no classifier scores as inputs. [Calibration and damage checks](controls.py) run the same judges on renders and on the exact synthetic reject sets. [Probes](probe.py) score forward-noised examples. The DDPM reward diagnostic re-encodes the grayscale mean in RGB before noising. Noise scales are matched through the channel mean. The quality of a generated image is measured separately.
* Each method/task/seed directory inside [results/dev](results/dev/) contains one `fits.json`, the synthetic-negative audit, the per-draw scores and original arrays. `x` in the compressed arrays has shape (120,16,16) for pilot floats or (120,16,16,3) for source uint8. Classifier ID −1 refers to a pilot ensemble or to an unguided DDPM. DDPM classifier ID k is a separate guide. Each uses the same 120 random histories within seed. A row in an audit is a training example available to the optimizer, not a claim about how often it was sampled.
* [Seed percentages](results/dev/seed_percent.csv), [counts](results/dev/counts.csv), [mean rates](results/dev/rates.csv) and [paired differences](results/dev/paired.csv) use percentages or percentage points except raw counts. [Outcome counts](results/dev/outcomes.csv) are exhaustive within each judge. [Transitions](results/dev/transitions.csv) pair reverse noise exactly. [Control counts](results/dev/controls.csv), [rotation fits](results/dev/rotation.csv), [damage counts](results/dev/damage.csv) and [rewards](results/dev/rewards.csv) supply diagnostic evidence. The damage columns `exact` and `exact_shift` denote template MSE of at most 10⁻⁶ on a scored middle. Only the analytic brightness column directly verifies a continuous latent.
* “Valid side” means an accepted best fit outside the strict middle. The fit can fall in the guard band or outside [0,1]. “Undetected” can include a diffuse glow. “Extra” counts disconnected pieces, which can be fragments or complete objects. “Mixed” is a two-direction strip test for rotation. A mixture with disconnected pieces is classified under extra in the exclusive table. Overlapping flags are retained in the raw scores. Inspect the unselected galleries before interpreting a label literally.
## Before and after sampling

* [What a tie can tell us](WHY_TIES.md) separates a property of the log product and static weighting from a claim about a dynamic sampler. [Judge calibration](CALIBRATION.md) documents false positives on constructed inputs and separate shape checks fixed before sampling.
* [Forward-only measurement](FORECAST_PLAN.md) uses matched observations of the two ends. [The implementation](forecast.py) records one row per probe, scale, side and guide, under each fit directory. [Aggregation](fit_forecast.py) checks that the measurements precede the draws and computes the cross-validation fits from the six pilot attributes. A previously written aggregate can be verified without overwriting it. `python -m halfway.check_analysis` uses fabricated data only.
* [Final-image classifier balance](TIES.md) is a separate diagnostic. [Code](ties.py) retains one row per draw, independently of the shape tests. For unguided outputs use all three binary classifiers as an ensemble, even on DDPM. For each guided DDPM arm, only its own classifier is used. `ties.csv` reports pooled descriptive counts, `ties_seeds.csv` splits them by fit and `ties_detail.csv` separates the DDPM classifiers. Empty groups receive zero counts and undefined conditional means. `near_share` is the average of the individual vote indicators, whereas group membership uses the average *absolute deviation*. `rejection` is the raw third probability, including when it was switched off during drawing. Balance and reward columns average log scores. The holdout measurements use the same rules.
