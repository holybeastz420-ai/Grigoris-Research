"""Resume the arXiv portion of papers.md. Only 'fetch' uses the network."""
import argparse
from pathlib import Path
import re
import subprocess
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
ROW = re.compile(
    r"^\| (\d{4}-\d\d-\d\d) \| \[(.+?)\]\(https://arxiv.org/abs/"
    r"(\d{4}\.\d{4,5}v\d+)\) · \3 \| ([^|]+?) \|", re.M
)


def ledger():
    entries = ROW.findall((HERE.parent / "papers.md").read_text(encoding="utf-8"))
    if not entries:
        raise SystemExit("No versioned arXiv rows. Check the table format in papers.md.")
    return entries


def fetch(key):
    pdf = HERE / "pdf" / (key + ".pdf")
    layout = HERE / "text" / (key + ".lay")
    if not pdf.is_file():
        with urlopen("https://arxiv.org/pdf/" + key, timeout=60) as response:
            data = response.read()
        if not data.lstrip().startswith(b"%PDF-"):
            raise SystemExit("Did not receive a PDF. Check the public link in papers.md.")
        pdf.parent.mkdir(exist_ok=True)
        pdf.write_bytes(data)
    layout.parent.mkdir(exist_ok=True)
    subprocess.run(["pdftotext", "-layout", str(pdf), str(layout)], check=True)
    print(layout)


def pages(key, first, last):
    path = HERE / "text" / (key + ".lay")
    if not path.is_file():
        raise SystemExit(f"Run the fetch command first for {key}.")
    blocks = path.read_text(encoding="utf-8").rstrip("\f").split("\f")
    if not 1 <= first <= last <= len(blocks):
        raise SystemExit(f"Use an inclusive PDF page range from 1 to {len(blocks)}.")
    for number in range(first, last + 1):
        print(f"\n--- PDF page {number} ---\n{blocks[number-1]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    queue = commands.add_parser("queue", help="Show pending readings, newest first")
    queue.add_argument("--all-years", action="store_true", help="Include older works")
    commands.add_parser("fetch", help="Download one version and extract local text").add_argument("key")
    show = commands.add_parser("pages", help="Read cached text, with 1-based PDF page numbers")
    show.add_argument("key")
    show.add_argument("first", type=int)
    show.add_argument("last", type=int)
    args = parser.parse_args()
    rows = ledger()
    if args.action == "queue":
        for date, title, key, status in rows:
            if (args.all_years or date >= "2024-01-01") and not status.startswith("Full"):
                print(date, key, status, title, sep="\t")
    elif args.key not in {r[2] for r in rows}:
        parser.error("Use the exact versioned ID in papers.md.")
    elif args.action == "fetch":
        fetch(args.key)
    else:
        pages(args.key, args.first, args.last)


if __name__ == "__main__":
    main()
