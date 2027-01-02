"""A CPU job per method/task/seed. Run from repo root with PYTHONPATH=gap."""
import argparse
import concurrent.futures as cf
import subprocess
import sys
import time

from halfway.protocol import CACHE, DEV, EXTRA, ROOT, SEEDS, SOURCE

ACTIONS = ("calibrate", "fit", "audit", "sample", "score", "probe", "forecast", "ties")


def tasks(stage):
    if stage == "dev":
        return [("source", t) for t in SOURCE] + [("pilot", t) for t in DEV]
    assert len(EXTRA) >= 4 and not set(EXTRA).intersection(DEV)
    return [("pilot", t) for t in EXTRA]


def block(method, task, seed, actions):
    from halfway import controls, learn, probe, sample
    for action in actions:
        if action == "calibrate":
            controls.calibrate(task)
        elif action == "fit":
            learn.manifest(method, task, seed)
        elif action == "audit":
            controls.audit(method, task, seed)
        elif action == "sample":
            sample.run(method, task, seed)
        elif action == "score":
            controls.evaluate(method, task, seed)
        elif action == "probe":
            probe.probe(method, task, seed)
        elif action == "ties":
            from halfway.ties import measure
            measure(method, task, seed)
        elif action == "forecast":
            from halfway.forecast import probe_model
            probe_model(method, task, seed)
        else:
            raise ValueError(action)


def worker(stage, actions, row):
    method, task, seed = row
    name = "_".join([stage, actions, method, task, str(seed)])
    folder = CACHE/"logs"/"halfway"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder/name
    start = time.monotonic()
    print("START", name, flush=True)
    with path.open("a") as log:
        cmd = [sys.executable, "-u", "-m", "halfway.batch", stage, actions,
               "--single", method, task, str(seed)]
        code = subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT)
    if code:
        print("FAILED", name, path.read_text()[-1600:], flush=True)
        return name
    print("DONE", name, round(time.monotonic()-start), flush=True)
    return None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["dev", "holdout"])
    p.add_argument("actions", help="comma-separated subset of "+", ".join(ACTIONS))
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--single", nargs=3, metavar=("METHOD", "TASK", "SEED"))
    args = p.parse_args()
    actions = args.actions.split(",")
    assert set(actions).issubset(ACTIONS) and 1 <= args.workers <= 4
    jobs = [(method, task, seed) for method, task in tasks(args.stage) for seed in SEEDS]
    if "calibrate" in actions:
        assert actions == ["calibrate"]
        jobs = [k for k in jobs if k[0] == "pilot" and k[2] == 0]
    if args.stage == "holdout" and "sample" in actions:
        assert not {"fit", "forecast"}.intersection(actions)
    if args.single:
        method, task, seed = args.single
        assert (method, task, int(seed)) in jobs
        block(method, task, int(seed), actions)
        return
    with cf.ThreadPoolExecutor(args.workers) as pool:
        futures = [pool.submit(worker, args.stage, args.actions, j) for j in jobs]
        errors = [name for f in cf.as_completed(futures) if (name := f.result())]
    if errors:
        raise SystemExit(f"Failed blocks {errors}")
    print("COMPLETE", args.stage, args.actions, len(jobs), flush=True)


if __name__ == "__main__":
    main()
