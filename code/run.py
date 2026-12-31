"""Run one CPU-only study stage into a fresh directory."""
import os
from pathlib import Path

# Set before importing NumPy or plotting libraries.
for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
                 "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"
os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[1]/"tmp"/"matplotlib"))

import argparse

from core import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["kernel"])
    parser.add_argument("--out", type=Path, default=ROOT/"results")
    args = parser.parse_args()
    out = args.out/"kernel"
    out.mkdir(parents=True, exist_ok=False)
    import kernels
    import circle
    kernels.run(out)
    circle.run(out)
    from verify import verify_kernel
    verify_kernel(out)
    from plots import kernel_figure
    kernel_figure(out)
    print(f"Kernel tables written to {out}")


if __name__ == "__main__":
    main()
