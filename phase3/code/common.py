"""Small deterministic output helpers shared by the Phase 3 scripts."""
import csv
import gzip
import io
import os
from contextlib import contextmanager
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RESULTS = Path(os.environ.get("PHASE3_RESULTS", ROOT / "results"))


@contextmanager
def csv_output(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".gz":
        with path.open("wb") as raw:
            with gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as stream:
                with io.TextIOWrapper(stream, encoding="utf-8", newline="") as file:
                    yield file
    else:
        with path.open("w", encoding="utf-8", newline="") as file:
            yield file


def write_table(path, records):
    if not records:
        raise ValueError(f"Empty table {path}")
    with csv_output(path) as file:
        writer = csv.DictWriter(file, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
