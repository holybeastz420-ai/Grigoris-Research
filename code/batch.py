"""Bounded CPU workers. Keep a record of completed seeds even on an interruption."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import json

import numpy as np

from core import write_rows


def _native(x):
    if isinstance(x, np.generic):
        return x.item()
    raise TypeError(type(x))


def execute(out, trials, worker, jobs, stem):
    out = Path(out)
    checkpoint = out/"_progress"/stem
    checkpoint.mkdir(parents=True, exist_ok=False)
    tasks = list(trials)
    results = {}
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        pending = {pool.submit(worker, t): i for i, t in enumerate(tasks)}
        for j, fut in enumerate(as_completed(pending), 1):
            i = pending[fut]
            row, trace, predictions = fut.result()
            results[i] = (row, trace, predictions)
            name = row["run"]
            (checkpoint/(name+".json")).write_text(json.dumps([row, trace], default=_native))
            np.save(checkpoint/(name+".npy"), predictions, allow_pickle=False)
            if j % 10 == 0 or j == len(tasks) or j == 1:
                print(f"{stem}: {j}/{len(tasks)} completed, last {name}", flush=True)
    ordered = [results[i] for i in range(len(results))]
    write_rows(out/(stem+".csv"), (r for r, _, _ in ordered))
    write_rows(out/(stem+"_trace.csv"), (t for _, trace, _ in ordered for t in trace))
    np.savez_compressed(out/(stem+"_predictions.npz"),
                        **{r["run"]: pred for r, _, pred in ordered})
