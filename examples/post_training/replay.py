"""Replay synthetic post-training batches on eight reserved GPUs. Standard library only."""
import argparse
import csv
import heapq
import json
from pathlib import Path
import sys

TRACE = Path(__file__).resolve().parents[2] / "docs/.vitepress/theme/rollouts.json"
FIELDS = ("batch", "size", "cards", "interval", "sync", "limit", "source", "version",
          "lag", "start", "generated", "scored", "train", "end", "sync_end",
          "uniform", "expired", "accepted", "work")


def read_trace(path, size):
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list) or not 1 <= len(data) <= 200:
        raise ValueError("expected 1 to 200 batches")
    for batch in data:
        if not isinstance(batch, list) or not 1 <= len(batch) <= 64:
            raise ValueError("expected 1 to 64 groups per batch")
        for group in batch:
            if not isinstance(group, dict) or set(group) != {"seconds", "rewards"}:
                raise ValueError("each group needs seconds and rewards")
            times, scores = group["seconds"], group["rewards"]
            if not (isinstance(times, list) and isinstance(scores, list)
                    and size <= len(times) == len(scores) <= 8):
                raise ValueError("group arrays must have the same length between --size and 8")
            if any(type(t) is not int or not 1 <= t <= 3600 for t in times):
                raise ValueError("seconds must be integers from 1 to 3600")
            if any(type(r) is not int or r not in (0, 1) for r in scores):
                raise ValueError("rewards must be 0 or 1")
    return data


def sample(batch, size, cards):
    # The next free worker takes the next completion. Break ties by GPU number.
    workers = [(0, i) for i in range(cards)]
    useful = []
    for group in batch:
        times = group["seconds"][:size]
        if len(set(group["rewards"][:size])) > 1:
            useful.extend(times)
        for duration in times:
            time, worker = heapq.heappop(workers)
            heapq.heappush(workers, (time + duration, worker))
    return max(workers)[0], useful


def replay(trace, cards, size, interval, sync, limit):
    """All batches in a window use the same frozen sampler version."""
    now = version = 0
    rows = []
    for first in range(0, len(trace), interval):
        window = trace[first:first + interval]
        source = version
        ready = now
        for offset, batch in enumerate(window):
            seconds, useful = sample(batch, size, cards)
            start = ready
            generated = start + seconds
            ready = generated + 2  # fixed external scoring delay
            train = max(now, ready)
            lag = version - source
            uniform = len(batch) * size - len(useful)
            expired = len(useful) if lag > limit else 0
            accepted = len(useful) - expired
            work = sum(useful) if accepted else 0
            n = 8 - cards
            now = train + (2 + (work + n - 1) // n if accepted else 0)
            rows.append(dict(batch=first + offset + 1, size=size, cards=cards,
                             interval=interval, sync=sync, limit=limit, source=source,
                             version=version, lag=lag, start=start, generated=generated,
                             scored=ready, train=train, end=now, sync_end="",
                             uniform=uniform, expired=expired, accepted=accepted, work=work))
            if accepted:
                version += 1
        # Count the last sync too, so the next window starts with fresh weights.
        now += sync
        rows[-1]["sync_end"] = now
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path, nargs="?", default=TRACE)
    parser.add_argument("--cards", type=int, choices=(2, 4, 6), help="generation GPUs out of 8")
    parser.add_argument("--size", type=int, choices=(2, 4, 8), default=4)
    parser.add_argument("--interval", type=int, choices=(1, 2, 3), default=2)
    parser.add_argument("--sync", type=int, choices=range(25), default=4)
    parser.add_argument("--limit", type=int, choices=(0, 1, 2), default=1)
    parser.add_argument("--csv", action="store_true", help="one split only (default 4+4)")
    args = parser.parse_args()
    try:
        trace = read_trace(args.trace, args.size)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    splits = [args.cards or 4] if args.csv or args.cards else [2, 4, 6]
    for cards in splits:
        rows = replay(trace, cards, args.size, args.interval, args.sync, args.limit)
        if args.csv:
            writer = csv.DictWriter(sys.stdout, fieldnames=FIELDS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
            return
        finish = rows[-1]["sync_end"]
        uniform, expired, accepted = (sum(r[k] for r in rows)
                                      for k in ("uniform", "expired", "accepted"))
        updates = sum(r["accepted"] > 0 for r in rows)
        print(f"{cards}+{8-cards} seconds={finish} updates={updates} uniform={uniform} "
              f"expired={expired} accepted={accepted} per_hour={accepted*3600/finish:.2f} "
              f"GPU-min={finish*8/60:.2f}")


if __name__ == "__main__":
    main()
