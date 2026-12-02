"""Timestamp-ordered, one-circular-at-a-time review of a public GCN sequence.

prepare fetches public archive versions. next prints only the next observation.
record accepts a JSON decision on stdin before the following observation opens.
Use a fresh reviewer for independent replication. Store runs outside the checkout.
"""
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from urllib.request import urlopen

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "next", "record"])
    parser.add_argument("directory", type=Path)
    parser.add_argument("ids", type=int, nargs="*")
    args = parser.parse_args()
    root = args.directory
    archive = root / "archive.json"
    if args.command == "prepare":
        root.mkdir(parents=True, exist_ok=True)
        records = []
        for cid in sorted(set(args.ids)):
            with urlopen(f"https://gcn.nasa.gov/circulars/{cid}.json", timeout=20) as response:
                item = json.load(response)
            if item["circularId"] != cid or not isinstance(item["createdOn"], int):
                raise ValueError("invalid circular metadata")
            records.append(item)
        records.sort(key=lambda x: (x["createdOn"], x["circularId"]))
        with archive.open("x") as f:
            json.dump(records, f)
        return
    records = json.loads(archive.read_text())
    for index, item in enumerate(records):
        decision = root / f"decision_{index:03}.json"
        if decision.exists():
            continue
        body = item["body"]
        if args.command == "next":
            print(item["circularId"], item["subject"], re.sub(r"\s+", " ", body)[:16000])
            return
        review = json.load(sys.stdin)
        if not review.get("action") or not review.get("candidate") or not review.get("quote") or review["quote"] not in re.sub(r"\s+", " ", body):
            raise ValueError("supply candidate, action and a verbatim quote from this circular")
        with decision.open("x") as f:
            json.dump(dict(review=review, circular=item["circularId"], createdOn=item["createdOn"],
                           body_sha256=hashlib.sha256(body.encode()).hexdigest()), f, indent=2)
        return
    print("Sequence complete")

if __name__ == "__main__":
    main()
