"""One-command rebuild in the repository-local ignored cache, never over the reference."""
import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys

CODE = Path(__file__).resolve().parent
REPO = CODE.parents[1]
CACHE = REPO / "tmp" / "p3"
BUILD = CACHE / "reproduction"


def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def main():
    args = argparse.ArgumentParser()
    args.add_argument("--only", choices=["all", "checkpoints", "grid", "trees"], default="all")
    args.add_argument("--workers", type=int, default=3)
    cfg = args.parse_args()
    if cfg.workers < 1:
        args.error("workers must be positive")
    out, pics = BUILD / "results", BUILD / "figures"
    for folder in (out, pics):
        folder.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PHASE3_RESULTS=str(out), OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1", MPLCONFIGDIR=str(CACHE/"mpl"),
               PYTHONHASHSEED="0")
    def run(name, *flags):
        print("\nRunning", name, *flags, flush=True)
        subprocess.run([sys.executable, "-u", CODE/name, *flags], env=env, cwd=REPO, check=True)

    def active(part):
        return cfg.only in ("all", part)

    run("check_stationary.py")
    if active("checkpoints"):
        run("fetch.py")
        run("checkpoints.py")
        run("verify_checkpoints.py")
        run("plot_checkpoints.py", "--output", pics/"checkpoints.png")
    if active("grid"):
        run("check_training.py")
        run("check_angles.py")
        run("train.py", "--workers", str(cfg.workers))
        run("summarize.py")
        run("verify_training.py")
        run("plot_training.py", "--out", pics)
    if active("trees"):
        run("forecast.py")
        run("check_forecast.py")
        run("trees.py", "--workers", str(cfg.workers))
        run("score_trees.py")
        run("verify_trees.py")
        run("plot_trees.py", "--output", pics/"trees.png")
    differences = []
    count = 0
    for folder in (out, pics):
        for ref in sorted((CODE.parent / folder.name).iterdir()):
            if ref.name.startswith("checkpoint"):
                group = "checkpoints"
            elif ref.name.startswith(("tree", "forecast")):
                group = "trees"
            else:
                group = "grid"
            if not active(group) and ref.name != "stationary.csv":
                continue
            count += 1
            dst = folder / ref.name
            if not dst.is_file() or sha(ref) != sha(dst):
                differences.append(ref.name)
    print(f"\nCompared {count} reference files. Rebuilt files are in {BUILD.relative_to(REPO)}")
    if differences:
        print("Files differing byte for byte:", *differences)
        print("Check numerical differences and environment versions before interpreting.")
        sys.exit(1)
    print("All selected files match byte for byte.")


if __name__ == "__main__":
    main()
