#!/usr/bin/env bash
# Use after the seed-zero classifier controls and the first nuisance-aware control.
set -euo pipefail
source gap/env.sh
task=$1
if [[ "$task" != position && "$task" != length ]]; then
    echo "Use position or length" >&2
    exit 2
fi
for seed in 1 2 3 4; do
    python -u gap/fit.py pilot,torus,coord "$task" "$seed"
    python -u gap/conflict.py pilot,torus,coord "$task" "$seed" --grid 0,3
    if [[ "$task" == length ]]; then
        python -u gap/nuisance.py --seeds "$seed"
    fi
done
python -u gap/band.py "$task" 0,1,2
