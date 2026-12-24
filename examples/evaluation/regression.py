"""Check a synthetic paired evaluation against example release criteria. No APIs needed."""
import argparse
import csv
from fractions import Fraction
import json
import math
from pathlib import Path
import re
import sys

DATA = Path(__file__).resolve().parents[2] / "docs/.vitepress/theme/evaluation.json"
COLUMNS = ("id", "group", "base", "candidate", "ms", "milli_yuan")
GROUPS = ("faq", "key")


def load(path):
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list) or not 2 <= len(rows) <= 10000:
        raise ValueError("expected 2 to 10000 paired results")
    ids = set()
    for row in rows:
        if not isinstance(row, dict) or set(row) != set(COLUMNS):
            raise ValueError("expected fields " + ", ".join(COLUMNS))
        name = row["id"]
        if not isinstance(name, str) or not re.fullmatch("[A-Za-z][A-Za-z0-9_-]{0,31}", name) or name in ids:
            raise ValueError("expected unique alphanumeric IDs starting with a letter")
        ids.add(name)
        if row["group"] not in GROUPS:
            raise ValueError(f"check {name}.group")
        for key, low, high in (("base", 0, 1), ("candidate", 0, 1), ("ms", 1, 3600000),
                               ("milli_yuan", 0, 1000000)):
            if type(row[key]) is not int or not low <= row[key] <= high:
                raise ValueError(f"check {name}.{key}")
    if {r["group"] for r in rows} != set(GROUPS):
        raise ValueError("both faq and key must be present")
    return rows


def wilson(hits, n):
    z = 1.96
    center = (hits + z*z/2) / (n + z*z)
    radius = z * math.sqrt(hits*(1 - hits/n) + z*z/4) / (n + z*z)
    return 100*max(0, center-radius), 100*min(1, center+radius)


def result(condition):
    return "通过" if condition else "未通过"


def evaluate(rows, weight=40, minimum=25, drop=5, latency=900, cost=25):
    """Keep exact rational traffic shares through the threshold comparisons."""
    weights = {"faq": 100-weight, "key": weight}
    parts = []
    shares = {}
    for name in GROUPS:
        items = [r for r in rows if r["group"] == name]
        n = len(items)
        shares[name] = Fraction(weights[name], n)
        base = sum(r["base"] for r in items)
        candidate = sum(r["candidate"] for r in items)
        diff = Fraction(100*(candidate-base), n)
        lost = [r["id"] for r in items if r["base"] > r["candidate"]]
        status = "证据不足" if n < minimum else result(diff >= -drop)
        parts.append((name, n, weights[name], 100*base/n, 100*candidate/n, float(diff),
                      *wilson(candidate, n), "|".join(lost), status))

    def weighted(key):
        return sum(shares[r["group"]] * r[key] for r in rows)

    base, candidate = weighted("base"), weighted("candidate")
    price = weighted("milli_yuan")/100
    cumulative = 0
    for row in sorted(rows, key=lambda r: r["ms"]):
        cumulative += shares[row["group"]]
        if cumulative >= 95:
            p95 = row["ms"]
            break
    checks = [result(candidate >= base), *(p[-1] for p in parts), result(p95 <= latency), result(price <= cost)]
    status = next(s for s in ("未通过", "证据不足", "通过") if s in checks)
    return dict(parts=parts, shares=shares, base=float(base), candidate=float(candidate),
                delta=float(candidate-base), p95=p95, price=float(price), checks=checks, status=status)


def export(rows, report, args):
    write = csv.writer(sys.stdout, lineterminator="\n").writerow
    if args.csv == "detail":
        write([*COLUMNS, "delta", "traffic_pct"])
        for row in rows:
            write([*(row[key] for key in COLUMNS), row["candidate"]-row["base"],
                   f'{float(report["shares"][row["group"]]):.6f}'])
        return
    write(["group", "count", "traffic_pct", "base_pct", "candidate_pct", "delta_pp", "wilson_low",
           "wilson_high", "regressions", "min_count", "max_drop_pp", "p95_ms", "max_ms",
           "yuan_per_1000", "max_yuan", "status"])
    for name, n, percent, base, candidate, diff, low, high, lost, status in report["parts"]:
        write([name, n, percent, *(f"{x:.2f}" for x in (base, candidate, diff, low, high)),
               lost, args.minimum, args.drop, "", "", "", "", status])
    write(["overall", len(rows), 100, *(f"{report[k]:.2f}" for k in ("base", "candidate", "delta")),
           "", "", "", "", "", report["p95"], args.latency, f'{report["price"]:.2f}', args.cost, report["status"]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, nargs="?", default=DATA)
    parser.add_argument("--weight", type=int, choices=range(10, 91, 5), default=40)
    parser.add_argument("--minimum", type=int, choices=(10, 20, 25, 40), default=25)
    parser.add_argument("--drop", type=int, choices=range(0, 21, 5), default=5)
    parser.add_argument("--latency", type=int, choices=range(800, 1201, 20), default=900)
    parser.add_argument("--cost", type=int, choices=range(15, 31), default=25)
    parser.add_argument("--csv", choices=("summary", "detail"))
    args = parser.parse_args()
    try:
        rows = load(args.path)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    report = evaluate(rows, args.weight, args.minimum, args.drop, args.latency, args.cost)
    if args.csv:
        export(rows, report, args)
        return
    for name, n, percent, base, candidate, diff, low, high, lost, status in report["parts"]:
        print(f"{name}: n={n} weight={percent}% {base:.2f}% -> {candidate:.2f}% "
              f"delta={diff:+.2f}pp Wilson95=[{low:.2f}, {high:.2f}] lost={lost or '-'} {status}")
    print(f'overall: {report["base"]:.2f}% -> {report["candidate"]:.2f}% '
          f'delta={report["delta"]:+.2f}pp p95={report["p95"]}ms cost={report["price"]:.2f}/1000')
    print(" / ".join(f"{key} {v}" for key, v in zip(("总分", "常规", "关键", "延迟", "费用"), report["checks"])))
    print("结论", report["status"])


if __name__ == "__main__":
    main()
