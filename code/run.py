"""CPU-only study. Use a fresh output path to preserve earlier results."""
import argparse
import os
from pathlib import Path

# These must be set before NumPy and plotting libraries are imported.
for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
                 "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"
ROOT = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(ROOT.parent/"tmp"/"matplotlib"))


def kernels(out):
    import circle
    import kernels as experiments
    from plots import kernel_figure
    from verify import verify_kernel
    out.mkdir(parents=True, exist_ok=False)
    experiments.run(out)
    circle.run(out)
    verify_kernel(out)
    kernel_figure(out)


def train(out, jobs):
    from batch import execute
    import support
    import training
    out.mkdir(parents=True, exist_ok=False)
    print("Maximum MLP derivative error", support.check_mlp(), flush=True)
    execute(out, training.trials(), training.run_trial, jobs, "fits")
    execute(out, support.trials(), support.run_trial, jobs, "support")
    import explain
    import statistics_tables
    from plots import training_figures
    from verify import verify_training
    explain.run(out)
    statistics_tables.run(out)
    verify_training(out)
    training_figures(out)


def report(out):
    """Print the prespecified test and the scope of the result even if it fails."""
    from core import CONFIG, read_rows
    c = CONFIG["training"]
    gaps = [r for r in read_rows(out/"paired_gaps.csv") if r["condition"] == "main"]
    primary, = [r for r in gaps if r["start"] == "ordinary"
                and int(r["d"]) == c["primary_dimension"] and int(r["width_I"]) == c["control_width"]]
    print("Primary RMSE: I {raw_a}, S {raw_b}. Paired I-S {raw_gap}, "
          "95% interval [{raw_gap_lo}, {raw_gap_hi}]. {raw_decision}.".format(**primary))
    large = [r for r in gaps if r["start"] == "ordinary" and int(r["width_I"]) >= c["control_width"]]
    count = sum(r["raw_decision"] == "supported" for r in large)
    print(f"Large-width ordinary-start cells passing the rule: {count}/{len(large)}.")


def check_files(folder, reference):
    """Stricter local reproducibility test. Different BLAS builds may change bytes."""
    def files(root):
        return {p.relative_to(root) for p in root.rglob("*")
                if p.is_file() and "_progress" not in p.parts}
    names = files(reference)
    if not names or files(folder) != names:
        raise AssertionError("Different file sets: "+str(names ^ files(folder)))
    changed = [str(p) for p in sorted(names) if (folder/p).read_bytes() != (reference/p).read_bytes()]
    if changed:
        raise AssertionError("File contents differ: "+", ".join(changed))
    print(f"Byte-identical to {reference} ({len(names)} files).")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["kernel", "train", "all", "verify"], nargs="?", default="all")
    parser.add_argument("--out", type=Path, default=ROOT.parent/"tmp"/"reproduce")
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--compare", action="store_true",
                        help="Compare all result files byte for byte against the checked-in run")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("Use at least one worker.")
    if args.stage == "verify":
        from verify import verify_kernel, verify_training
        verify_kernel(ROOT/"results"/"kernel")
        verify_training(ROOT/"results"/"training")
        report(ROOT/"results"/"training")
        return
    stages = ["kernel", "training"] if args.stage == "all" else [
        "training" if args.stage == "train" else "kernel"]
    for stage in stages:
        if (args.out/stage).exists():
            parser.error(f"{args.out/stage} already exists. Choose a fresh --out directory.")
    for stage in stages:
        folder = args.out/stage
        if stage == "kernel":
            kernels(folder)
        else:
            train(folder, args.jobs)
            report(folder)
        if args.compare:
            check_files(folder, ROOT/"results"/stage)


if __name__ == "__main__":
    main()
