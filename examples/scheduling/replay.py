"""Replay a two-tenant queue. No cluster, credentials or GPU required."""
import argparse
import csv
from itertools import groupby
import json
from pathlib import Path
import re
from statistics import mean
import sys

DEFAULT = Path(__file__).resolve().parents[2] / "docs/.vitepress/theme/jobs.json"
FIELDS = ("id", "arrival", "gpus", "duration", "start", "end", "wait")
MODES = ("fixed", "shared", "borrow")


def load_jobs(path, delay):
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list) or not 1 <= len(data) <= 200:
        raise ValueError("expected 1 to 200 jobs")
    seen = set()
    for job in data:
        if not isinstance(job, dict) or set(job) != set(FIELDS[:4]):
            raise ValueError("expected id, arrival, gpus and duration")
        name = job["id"]
        if not isinstance(name, str) or not re.fullmatch(r"[AB][1-9][0-9]{0,5}", name) or name in seen:
            raise ValueError("expected a unique job id such as A1 or B2")
        seen.add(name)
        for key, low, high in (("arrival", 0, 10000), ("gpus", 1, 2), ("duration", 1, 1000)):
            if type(job[key]) is not int or not low <= job[key] <= high:
                raise ValueError(f"check {name}.{key}")
        if name[0] == "B":
            job["arrival"] += delay
    return sorted(data, key=lambda j: (j["arrival"], j["id"]))


def replay(jobs, mode, share):
    """Advance between arrival/completion events. Running jobs cannot be evicted."""
    quota = {"A": share, "B": 8 - share}
    future = [dict(j) for j in jobs]
    running, waiting, results = [], [], []
    while future or running or waiting:
        events = [j["end"] for j in running] + [j["arrival"] for j in future]
        if not events:
            raise ValueError("unschedulable head job")
        now = min(events)
        running = [j for j in running if j["end"] > now]
        while future and future[0]["arrival"] == now:
            waiting.append(future.pop(0))
        while waiting:
            free = 8
            left = quota.copy()
            for j in running:
                free -= j["gpus"]
                left[j["id"][0]] -= j["gpus"]
            candidates, checked = [], set()
            for j in waiting:
                team = j["id"][0]
                if team in checked:
                    continue
                checked.add(team)
                over = left[team] < j["gpus"]
                if j["gpus"] <= free and not (mode == "fixed" and over):
                    candidates.append((mode == "borrow" and over, j["arrival"], j["id"], j))
            if not candidates:
                break
            job = min(candidates)[-1]
            waiting.remove(job)
            job.update(start=now, end=now + job["duration"], wait=now - job["arrival"])
            results.append(job)
            running.append(job)
    return sorted(results, key=lambda j: (j["arrival"], j["id"]))


def report(rows, mode):
    end = max(r["end"] for r in rows)
    allocated = sum(r["duration"] * r["gpus"] for r in rows)
    print(f"{mode}: finish={end} min, allocated={allocated} GPU-min, "
          f"occupancy={100 * allocated / (8 * end):.2f}%")
    for team, group in groupby(sorted(rows, key=lambda j: j["id"]), key=lambda j: j["id"][0]):
        waits = [r["wait"] for r in group]
        print(f"  {team}: mean_wait={mean(waits):.2f} min, max_wait={max(waits)} min")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jobs", nargs="?", type=Path, default=DEFAULT)
    parser.add_argument("--policy", choices=MODES)
    parser.add_argument("--quota-a", type=int, choices=range(2, 7), default=4)
    parser.add_argument("--delay-b", type=int, choices=range(9), default=0)
    parser.add_argument("--csv", action="store_true")
    args = parser.parse_args()
    try:
        jobs = load_jobs(args.jobs, args.delay_b)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if args.csv:
        writer = csv.DictWriter(sys.stdout, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(replay(jobs, args.policy or "borrow", args.quota_a))
    else:
        for mode in [args.policy] if args.policy else MODES:
            report(replay(jobs, mode, args.quota_a), mode)


if __name__ == "__main__":
    main()
