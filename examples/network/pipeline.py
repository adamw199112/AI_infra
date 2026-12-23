"""Lesson 88. Simulate a decimal 16 MB transfer without using network hardware."""
import argparse
import csv
from fractions import Fraction
import sys

CHUNKS = (1, 2, 4, 8, 16, 32, 64)
COLUMNS = ("path", "chunk", "stage", "start_us", "end_us")


def schedule(path, chunks, stages):
    """Each resource serves chunks in order. A chunk follows the stage order."""
    free = [Fraction(0)] * len(stages)
    for chunk in range(1, chunks + 1):
        ready = Fraction(0)
        for i, (name, rate) in enumerate(stages):
            start = max(ready, free[i])
            duration = 2 + Fraction(16_000, chunks * rate)
            ready = free[i] = start + duration
            yield path, chunk, name, start, ready


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chunks", type=int, choices=CHUNKS, default=4)
    parser.add_argument("--direct", type=int, choices=(12, 20), default=20,
                        help="assumed direct-path GB/s (default 20)")
    parser.add_argument("--csv", action="store_true", help="print the schedule only")
    args = parser.parse_args()
    host = list(schedule("host", args.chunks, [("D2H", 25), ("NET", 20), ("H2D", 25)]))
    direct = list(schedule("direct", args.chunks, [("GDR", args.direct)]))
    # Independent bounds from the bottleneck stage and serial transfer time.
    assert host[-1][-1] == 804 + 2 * args.chunks + Fraction(1280, args.chunks)
    assert direct[-1][-1] == 2 * args.chunks + Fraction(16_000, args.direct)
    writer = csv.writer(sys.stdout, lineterminator="\n") if args.csv else None
    if writer:
        writer.writerow(COLUMNS)
    else:
        print(*COLUMNS)
    for path, chunk, stage, start, end in host + direct:
        row = (path, chunk, stage, f"{float(start):.6f}", f"{float(end):.6f}")
        if writer:
            writer.writerow(row)
        else:
            print(*row)
    if not writer:
        print(f"host_us={float(host[-1][-1]):.6f} direct_us={float(direct[-1][-1]):.6f}")


if __name__ == "__main__":
    main()
