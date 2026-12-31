"""Inspect the saved searches and citation chains offline. Output is tab-separated."""
import argparse
import csv
from pathlib import Path
import sys
from urllib.parse import urlencode

HERE = Path(__file__).resolve().parent
TABLES = {
    "log": ("search-log.csv", "id"),
    "hits": ("search-hits.csv", "id"),
    "repos": ("github-results.csv", "id"),
    "authors": ("author-records.csv", "source"),
    "citations": ("citation-hits.csv", "seed"),
    "coverage": ("citation-log.csv", "seed"),
}


def citation_links(seed):
    """Recreate public Semantic Scholar links without running a search."""
    with (HERE / "citation-log.csv").open(encoding="utf-8", newline="") as fh:
        known = {r["seed"] for r in csv.DictReader(fh)}
    if seed not in known:
        raise SystemExit("Choose one seed from citation-log.csv.")
    key = "c83fd76b5d251654565c9562fdce1abcfddbdf33" if seed == "B38" else "ARXIV:" + seed
    query = urlencode({"fields": "title,year,externalIds", "limit": 500})
    for kind in ("citations", "references"):
        print(f"https://api.semanticscholar.org/graph/v1/paper/{key}/{kind}?{query}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("table", choices=[*TABLES, "links"])
    parser.add_argument("key", nargs="?", default="", help="Topic, query ID, author source or citation seed")
    parser.add_argument("--contains", default="", help="Case-insensitive substring in any field")
    parser.add_argument("--source", default="", help="Exact source label, e.g. OpenReview")
    args = parser.parse_args()
    if args.table == "links":
        return citation_links(args.key)
    filename, column = TABLES[args.table]
    with (HERE / filename).open(encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        out = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
        out.writerow(reader.fieldnames)
        for row in reader:
            key = row[column]
            if args.key and args.key != key:
                if column != "id" or len(args.key) != 1 or not key.startswith(args.key):
                    continue
            if args.source and row.get("source") != args.source:
                continue
            if args.contains.casefold() in " ".join(row.values()).casefold():
                out.writerow(row.values())


if __name__ == "__main__":
    try:
        main()
    except BrokenPipeError:
        pass
