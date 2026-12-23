"""Replay two ranks and one communication stream. All times are simulated microseconds."""
import argparse
import csv
import sys

BUCKETS = (1, 2, 3, 6)
COLUMNS = ("bucket", "ready_us", "start_us", "end_us")
LOCAL_READY_US = (1000, 2000, 3000, 4000, 5000, 6000)
TRANSFER_US = 600  # One 4 MiB gradient in this teaching model.


def replay(bucket=2, latency=200, lag=0):
    """Return one row per bucket. The first field is its one-based index."""
    if bucket not in BUCKETS or latency < 0 or lag < 0:
        raise ValueError("choose 1, 2, 3 or 6 gradients and nonnegative times")
    slow_ready = tuple(t + lag for t in LOCAL_READY_US)
    rows = []
    stream_free = 0
    for i in range(0, len(LOCAL_READY_US), bucket):
        local = LOCAL_READY_US[i:i + bucket]
        remote = slow_ready[i:i + bucket]
        ready = max(max(local), max(remote))
        start = max(ready, stream_free)
        stream_free = start + latency + TRANSFER_US * len(local)
        rows.append((len(rows) + 1, ready, start, stream_free))
    return rows


def nonnegative(value):
    n = int(value)
    if n < 0:
        raise argparse.ArgumentTypeError("expected a nonnegative integer in microseconds")
    return n


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bucket", type=int, choices=BUCKETS, default=2,
                        help="gradients per bucket (default 2)")
    parser.add_argument("--latency", type=nonnegative, default=200,
                        help="startup cost per bucket in microseconds (default 200)")
    parser.add_argument("--lag", type=nonnegative, default=0,
                        help="second rank's start delay in microseconds (default 0)")
    parser.add_argument("--csv", action="store_true", help="write only the bucket table")
    args = parser.parse_args()
    rows = replay(args.bucket, args.latency, args.lag)
    if args.csv:
        writer = csv.writer(sys.stdout, lineterminator="\n")
        writer.writerow(COLUMNS)
        writer.writerows(rows)
        return

    print(*COLUMNS)
    for row in rows:
        print(*row)
    compute_end = LOCAL_READY_US[-1] + args.lag
    end = rows[-1][-1]
    comm = sum(stop - start for _, _, start, stop in rows)
    tail = end - compute_end
    assert comm == len(rows) * args.latency + len(LOCAL_READY_US) * TRANSFER_US
    assert 0 <= tail <= comm
    print(f"compute_end_us={compute_end} comm_us={comm} tail_us={tail} total_us={end}")


if __name__ == "__main__":
    main()
