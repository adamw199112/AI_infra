"""Replay a five-minute synthetic burst. Python 3.10+, no dependencies."""
import argparse
import csv
import sys
from collections import deque
from fractions import Fraction

COLUMNS = ("policy", "slot", "arrivals", "ready", "starting", "capacity",
           "served", "queue", "sameSlot", "slotCostCNY")


def replay(policy, delay=0, price=3):
    """Policy 0 books two more replicas for slots 1–5. Others start at 2/3/4."""
    queue = deque()
    # Track each reservation as (first paid slot, first serving slot, last slot).
    reservations = [(1, 1, 10)] * (policy or 2)
    if policy == 0:
        reservations += [(1, 3, 5)] * 2
    for slot in range(1, 11):
        active = [r for r in reservations if r[0] <= slot <= r[2]]
        ready = sum(slot >= r[1] for r in active)
        starting = len(active) - ready
        count = 210 if 3 + delay <= slot <= 5 + delay else 90
        queue.extend([slot] * count)
        capacity = ready * 60
        served = min(len(queue), capacity)
        on_time = sum(queue.popleft() == slot for _ in range(served))
        cost = Fraction(2 * len(active) * price * 30, 3600)
        yield dict(zip(COLUMNS, (policy, slot, count, ready, starting, capacity,
                                 served, len(queue), on_time, f"{float(cost):.6f}")))
        if policy and queue and len(active) < 4:
            reservations.append((slot + 1, slot + 3, 10))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--delay", type=int, choices=(0, 30, 60), default=0,
                        help="actual burst delay in seconds")
    parser.add_argument("--price", type=int, choices=range(1, 21), default=3,
                        help="CNY per GPU-hour")
    parser.add_argument("--target", type=int, choices=range(50, 101), default=95,
                        help="minimum percentage completed in the arrival slot")
    parser.add_argument("--csv", action="store_true", help="write the per-slot CSV to stdout")
    args = parser.parse_args()
    if args.csv:
        writer = csv.DictWriter(sys.stdout, fieldnames=COLUMNS, lineterminator="\n")
        writer.writeheader()
    else:
        print("policy   sameSlot  remaining   costCNY   per1kCNY")
    feasible = []
    for policy in (2, 3, 4, 0):
        rows = list(replay(policy, args.delay // 30, args.price))
        count = sum(r["arrivals"] for r in rows)
        good = sum(r["sameSlot"] for r in rows)
        left = rows[-1]["queue"]
        assert count == sum(r["served"] for r in rows) + left == 1260
        paid = sum(r["ready"] + r["starting"] for r in rows)
        bill = Fraction(paid * args.price, 60)
        if 100 * good >= count * args.target and left == 0:
            feasible.append((bill, -good, policy))
        if args.csv:
            writer.writerows(rows)
        else:
            print(f"{policy:6} {good:10} {left:10} {float(bill):9.2f} {float(bill*1000/good):10.3f}")
    if not args.csv:
        print("lowest eligible cost: policy", min(feasible)[-1])


if __name__ == "__main__":
    main()
