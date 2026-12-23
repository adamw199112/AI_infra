"""第 92 课 · 从双进程 AllReduce 原始时间戳重建窗口与逐轮 CSV。"""

import argparse
import csv
import json
from pathlib import Path
from statistics import median
import sys


TRACE = Path(__file__).resolve().parents[2] / "docs/.vitepress/theme/gloo-trace.json"
FIELDS = ["round", "bytes", "delayed_rank", "enter0_ns", "exit0_ns", "enter1_ns",
          "exit1_ns", "gap_ns", "tail_ns", "window_ns"]


def rows_for(group):
    for i, stamp in enumerate(group["ns"], 1):
        a, b, c, d = stamp
        if not (min(a, c) == 0 and b >= a and d >= c and min(b, d) >= max(a, c)):
            raise ValueError(f"invalid local timestamps {stamp}")
        gap, tail = abs(a - c), max(b, d) - max(a, c)
        total = max(b, d) - min(a, c)
        assert gap + tail == total
        yield [i, group["bytes"], group["late"], *stamp, gap, tail, total]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", nargs="?", type=Path, default=TRACE)
    parser.add_argument("--bytes", type=int, choices=(4096, 262144, 4194304))
    parser.add_argument("--late", type=int, choices=(-1, 0, 1))
    parser.add_argument("--csv", action="store_true")
    args = parser.parse_args()
    data = json.loads(args.trace.read_text(encoding="utf-8"))
    if data["ranks"] != 2 or data["backend"] != "gloo":
        parser.error("expected a two-rank Gloo trace")
    writer = csv.writer(sys.stdout, lineterminator="\n")
    if args.csv:
        writer.writerow(FIELDS)
    else:
        print("bytes delayed_rank gap_us tail_us window_us (medians)")
    for group in data["groups"]:
        if args.bytes is not None and args.bytes != group["bytes"]:
            continue
        if args.late is not None and args.late != group["late"]:
            continue
        rows = list(rows_for(group))
        if len(rows) != data["rounds"]:
            raise ValueError("incomplete group")
        if args.csv:
            writer.writerows(rows)
        else:
            times = [median(row[k] for row in rows) / 1000 for k in (-3, -2, -1)]
            print(group["bytes"], group["late"], *(f"{t:.3f}" for t in times))


if __name__ == "__main__":
    main()
