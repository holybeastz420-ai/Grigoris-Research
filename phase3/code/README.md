# Rebuild the Phase 3 measurements

Run from the repository root. With [these dependencies](requirements.txt) available, use

~~~sh
python3 phase3/code/reproduce.py
~~~

The entry point sets single-thread BLAS per process and defaults to three workers for the training jobs. Pass `--workers 1` to reduce concurrency. The setup used Python 3.12.14 on Linux with four CPU equivalents and 16 GiB of RAM, without a GPU. For a new environment, install the pinned packages inside the repository if needed.

~~~sh
python3 -m venv tmp/phase3-venv
tmp/phase3-venv/bin/python -m pip install -r phase3/code/requirements.txt
tmp/phase3-venv/bin/python phase3/code/reproduce.py
~~~

After installation, `--only grid` and `--only trees` run offline. `--only checkpoints` runs the static model analysis. The full and checkpoint modes need network access on first use to fetch ~1.96 GB of public, ungated data from Hugging Face. The loader uses the exact revisions and SHA256 digests in [models.json](models.json), verifies each file on reuse, and interprets only expected BF16 tensors and JSON. It never executes downloaded code. Weights remain in `tmp/p3/weights` and are excluded from git.

The default output is `tmp/p3/reproduction/{results,figures}`. The program runs the numerical checks, writes fresh data, then compares the new files with the committed references by SHA256. A nonzero exit calls attention to a failed check or differing file. Library builds, CPU floating-point order, compression or fonts can change bytes across machines. Inspect the numerical tests and actual differences in that case. The individual Python scripts default to the reference directories unless the parent sets `PHASE3_RESULTS` or passes an output flag. Use the entry point above for an isolated replay.

## Code and outputs

| Stage | Calculation | Checks and interpretation |
|---|---|---|
| Stationary example | [check_stationary.py](check_stationary.py) | Scalar finite differences, Hessian eigenvalues and [assumptions](../01-stationarity.md) |
| Pretrained weights | [fetch.py](fetch.py), [checkpoints.py](checkpoints.py) | [Independent decoder and null controls](verify_checkpoints.py), [protocol](../02-protocol.md) |
| Four tasks | [training.json](training.json), [data.py](data.py), [gated.py](gated.py), [train.py](train.py) | [Gradient tests](check_training.py), [aggregation](summarize.py), [trial audit](verify_training.py), [angular derivative](check_angles.py), [protocol](../03-protocol.md) |
| Held-out forecast | [forecast.py](forecast.py), [trees.json](trees.json), [trees.py](trees.py) | [Quadrature](check_forecast.py), [scoring](score_trees.py), [independent audit](verify_trees.py), [protocol](../04-protocol.md) |

[All raw and summary tables](../results/) are plain CSV or gzip-compressed CSV. No fitted weights are needed for the tables. Checkpoint rows are indexed from zero. The grid key is seed, task, gate, start and arm. The variable `half` is −1 for non-crossings. `weighted` is missing when every output contribution vanishes. The calibrated low arm reuses the primary .2 fit. Loss columns `s0` through `s512` are training MSE before training and after each update. The tree key is dimension, gate, tree, seed, regime and variant. Low is common to both rate comparisons. High uses the normalized rate, and common_high uses the low learning rate. Empty crossing fields indicate no qualifying crossing. All five seeds are paired within each contrast. See the [run ledger](../run-log.md) for failures, verification and repeats.
