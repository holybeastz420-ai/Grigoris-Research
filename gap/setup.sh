#!/usr/bin/env bash
# Run in a fresh Python 3.12 virtualenv from the repo root.
set -euo pipefail
source gap/env.sh
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r gap/requirements.txt
if [[ ! -d "$TMPDIR/authors/.git" ]]; then
    git clone https://github.com/jdeschena/ddpm-zero-shot-interpolation.git "$TMPDIR/authors"
    git -C "$TMPDIR/authors" checkout --detach 823c20d153f0349e22b792e8eff13b3817b23369
fi
python gap/check.py
python gap/dots.py
