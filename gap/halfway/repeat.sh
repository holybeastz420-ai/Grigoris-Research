#!/usr/bin/env bash
# From repo root with gap/setup.sh already run and the Python environment activated.
set -euo pipefail
source gap/env.sh
export PYTHONPATH="$PWD/gap${PYTHONPATH:+:$PYTHONPATH}"
export HALFWAY_RESULTS="$PWD/tmp/gap/halfway-replication"
workers=${WORKERS:-4}
python -m halfway.check
python -m halfway.check_analysis
python -m halfway.batch dev calibrate --workers "$workers"
python -m halfway.batch dev fit --workers "$workers"
python -m halfway.forecast
python -m halfway.batch dev forecast --workers "$workers"
python -m halfway.fit_forecast measure
python -m halfway.batch dev audit,sample,score,probe,ties --workers "$workers"
python -m halfway.tables dev
python -m halfway.gallery dev
python -m halfway.physical --controls
python -m halfway.physical
python -m halfway.ties dev
python -m halfway.fit_forecast fit
