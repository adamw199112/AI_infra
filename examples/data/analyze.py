"""Lesson 100. Check a measure.py trace and export per-batch intervals."""
import argparse
import csv
import json
from pathlib import Path
import sys

TRACE = Path(__file__).resolve().parents[2] / "docs/.vitepress/theme/loader-trace.json"
FIELDS = "workers,prefetch,trial,step,first_id,samples,wait_ns,consumer_ns,total_ns"


def records(trace):
    seen = set()
    for run in trace["runs"]:
        w, p, trial = run["workers"], run["prefetch"], run["trial"]
        key = w, p, trial
        if (key in seen or (w, p) not in {(0, None), (1, 2), (2, 1), (2, 4)}
                or not 1 <= trial <= trace["trials"] or run["warmup_ns"] <= 0
                or len(run["rows"]) != trace["steps"]):
            raise ValueError(f"invalid or incomplete run {key}")
        seen.add(key)
        for i, (first, wait, consumer) in enumerate(run["rows"], 1):
            if (first != (trace["warmup"] + i - 1) * trace["batch"]
                    or not all(type(t) is int and t > 0 for t in (wait, consumer))):
                raise ValueError(f"check step {i} in {key}")
            yield [w, p, trial, i, first, trace["batch"], wait, consumer, wait + consumer]
    if len(seen) != 4 * trace["trials"]:
        raise ValueError("missing runs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path, nargs="?", default=TRACE)
    parser.add_argument("--workers", type=int, choices=(0, 1, 2))
    parser.add_argument("--prefetch", type=int, choices=(1, 2, 4))
    parser.add_argument("--trial", type=int)
    parser.add_argument("--csv", action="store_true")
    args = parser.parse_args()
    trace = json.loads(args.trace.read_text(encoding="utf-8"))
    filters = args.workers, args.prefetch, args.trial
    groups = {}
    for row in records(trace):
        if all(x is None or x == y for x, y in zip(filters, row)):
            groups.setdefault(tuple(row[:2]), []).append(row)
    if not groups:
        parser.error("no matching measurements")
    if args.csv:
        writer = csv.writer(sys.stdout, lineterminator="\n")
        writer.writerow(FIELDS.split(","))
        for group in groups.values():
            writer.writerows(group)
        return
    print("workers prefetch samples wait_ms total_ms wait_pct samples/s")
    for (workers, depth), rows in groups.items():
        samples, wait, elapsed = (sum(r[k] for r in rows) for k in (5, 6, 8))
        print(workers, depth or "-", samples, f"{wait/1e6:.3f}", f"{elapsed/1e6:.3f}",
              f"{100*wait/elapsed:.2f}", f"{samples*1e9/elapsed:.2f}")


if __name__ == "__main__":
    main()
