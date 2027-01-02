# Source from repo root. Supply your own Python 3.12 environment before sourcing.
export TMPDIR="$PWD/tmp/gap"
export PIP_CACHE_DIR="$TMPDIR/pip-cache"
export MPLCONFIGDIR="$TMPDIR/mpl"
export XDG_CACHE_HOME="$TMPDIR/cache"
export PYTHONHASHSEED=0
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
mkdir -p "$TMPDIR"/{ck,logs,draws} gap/results gap/figures
