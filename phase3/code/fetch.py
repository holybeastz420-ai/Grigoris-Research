"""Download immutable, public safetensors and configs. Never runs model code."""
import hashlib
import json
import sys
from pathlib import Path
from urllib.request import Request, urlopen

HERE = Path(__file__).resolve().parent
CACHE = HERE.parents[1] / "tmp" / "p3" / "weights"
MODELS = json.loads((HERE / "models.json").read_text())


def directory(record):
    return CACHE / record["revision"]


def verified(path, digest):
    if not path.exists():
        return False
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest() == digest


def download(record, filename, sha, size=None):
    path = directory(record) / filename
    if verified(path, sha):
        print("Cached", record["id"], filename, flush=True)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".partial")
    url = f"https://huggingface.co/{record['id']}/resolve/{record['revision']}/{filename}"
    offset = 0
    with open(part, "wb") as out:
        while size is None or offset < size:
            headers = {"User-Agent": "Academic-GLU-study/1.0"}
            if size:
                stop = min(size, offset + 32 * 1024**2) - 1
                headers["Range"] = f"bytes={offset}-{stop}"
            with urlopen(Request(url, headers=headers), timeout=150) as response:
                if response.status == 206:
                    if response.getheader("Content-Range") != f"bytes {offset}-{stop}/{size}":
                        raise ValueError("Range mismatch")
                elif response.status != 200 or offset:
                    raise ValueError("Unexpected status")
                else:
                    stop = size - 1 if size else None
                while chunk := response.read(1024**2):
                    out.write(chunk)
                    offset += len(chunk)
                if not size:
                    break
                if offset != stop + 1:
                    raise IOError(f"Truncated response at {offset} bytes")
    if not verified(part, sha):
        raise ValueError(f"SHA256 mismatch for {filename}")
    part.replace(path)
    print("Verified", record["id"], filename, offset, sha, flush=True)


if __name__ == "__main__":
    for row in MODELS:
        if len(sys.argv) > 1 and row["id"] not in sys.argv[1:]:
            continue
        download(row, "config.json", row["config_sha256"])
        download(row, "model.safetensors", row["weights_sha256"], row["size"])
