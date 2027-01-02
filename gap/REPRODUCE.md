# Reproducing the gap experiments

Run from the repository root using a fresh Python 3.12 environment. CPU only. No model downloads. The setup script installs the pinned wheels, clones the original research implementation into the ignored cache, verifies the released dataset and sampler, checks the architecture, and tests the detectors. The archived pilot is unpacked under `tmp/gap/upload` after a digest check. The source code loader requires [this commit](https://github.com/jdeschena/ddpm-zero-shot-interpolation/tree/823c20d153f0349e22b792e8eff13b3817b23369).

```bash
python3 -m venv .venv
source .venv/bin/activate
bash gap/setup.sh
source gap/env.sh
```

Local checkpoints and generated images are kept in `tmp/gap`. The scripts reuse them on reruns. Use a fresh clone for an independent clean run. Each process uses one CPU thread. Parallelize disjoint jobs only. Run the pilot imports once via setup before starting parallel sessions.

## Source training at 64 pixels (background)

```bash
python gap/fit_source.py ddpm 0
python gap/fit_source.py clf 0,1,2,3,4,5,6,7,8,9
```

The [execution record](RUN_LOG.md) distinguishes the 16-pixel tests from the background training job. No 64-pixel diffusion samples enter any comparison. The single classifier response grid, measured before the scope change, can be regenerated independently after training classifier 0.

```bash
PYTHONPATH=gap python - <<'PY'
from sample_source import load, response
from source import ROOT
p = ROOT/"gap/results/source_samples"
p.mkdir(exist_ok=True)
response(*load("source", "clf0", "raw")[:2]).to_csv(p/"response0.csv", index=False)
PY
```

Fit histories log the previous 100 updates. Fields `mse` and `acc2` are the DDPM's noise loss and classifier accuracy on the training batch using its first two logits, respectively. All classifier training losses use 1,000 logits. The sampler passes an empty kwargs dict instead of dummy class labels because the paper wrapper ignores the dummy y. A preflight check without the required dict failed, then passed with this fix. It also verifies the function against the derivative of the log-sigmoid margin. SDPA replaces legacy dot-product attention with equivalent operations. In the unit test on three attention shapes, maximum forward and backward differences were below 1e-6. FP32 is used throughout. The local loader samples shuffled epochs and uses the source dataset in memory, with the same cropping (identity), scaling and horizontal flip policy. Random number consumption differs from the MPI script.

## Initial conflict and controls

```bash
python gap/fit.py pilot,nomix,torus,coord position,length 0
python gap/conflict.py pilot,nomix,torus,coord position,length 0
python gap/trajectory.py
```

`fit.py` calls the uploaded training function. `conflict.py` calls its classifier-guidance function and scores the original guidance modes. Learned denoiser trajectories are verified to reproduce the primary saved batch before reporting branch diagnostics. In the analytical control, the training images are treated as a uniform empirical prior. No assumption that this is the learned prior is required.
## Diagnosis after the first pilot fit

```bash
python gap/switch.py
python gap/fig_trace.py
python gap/bridge.py check
python gap/bridge.py position
python gap/bridge.py length
python gap/source_report.py
python gap/sym_report.py
```

The switch experiment reuses any constant-weight outputs already in the cache. The 16-pixel bridge fits fresh source models on the pilot images. No pilot labels enter the source denoiser. In its coordinate variant, the first layer gains one zero-initialized, learned horizontal ramp coefficient per feature channel. The test confirms identical initial first-layer responses and nonzero response to a manually changed coefficient in a copy. The sampling code uses the same source procedure on both. The local pilot classifier routine sets the thread count on import, after which the adapter sets it back to one.
## Independent checks

```bash
python gap/guidance_probe.py
python gap/orbit.py
```

The classifier preference check measures the excess of −log p(left) − log p(right) above log 4. Zero is the objective's optimum. It does not check whether an image contains an object. For the pilot use 256 fresh paired nuisance and noise draws per condition and average log objectives over its three classifiers. These are diagnostic comparisons of preferences, not causal evidence about trajectories on their own.

For each length draw the independent alignment check takes the angle of the first circular moment of columns (weighted by intensity above half white). It rolls by the nearest integer shift to place that center at x = 8, without using length, the template error, or a target z. It then uses the original pilot judge once. The orbit baseline averages the same sample's score over every integer x shift. Calibration uses exact renderings with z uniform on [.35, .65]. Orbit scores for position measure chance success associated with arbitrary placement.
## Replicated controls

The scope changed during the next seed. Reproduce just the completed cells below. The longer symmetry.sh sweep and band.py follow-up are historical plans. The orbit table is the original seed-zero table, made before seed 1.

```bash
python gap/nuisance.py
python gap/fit.py pilot,torus,coord position,length 1
python gap/conflict.py pilot,torus,coord position,length 1 --grid 0,3
python gap/source_report.py
python gap/sym_report.py
```
## Fixed-sampler swaps

```bash
python gap/swap.py both
python gap/swap.py both --check
python gap/swap_report.py
```

[Swap protocol](SWAP_PLAN.md). The source/source and coordinate/source first batches in each half are regenerated and checked byte-for-byte against bridge.py at zero and, for the primary half, 30. Reuse the other identical reference batches. A first attempt stopped at the first length weight-30 hybrid because the check identified an arm by weight and denoiser only. This incorrectly compared a source denoiser with a pilot classifier against the unguided archive (both had classifier ID −1). The assertion failed before saving any weight-30 output. Added the classifier family to the match and verified the 37 existing settings were all at other coefficients. Resumed and regenerated the interrupted batch with the same seed. No output from the interrupted batch was analyzed.
