"""第 117 课 · 两份评测结果各有五行，为什么只能比较两道题？"""

from collections import defaultdict

manifest = {f"Q{i}": f"{i}+{i}" for i in range(1, 6)}
baseline = [(f"Q{i}", f"{i}+{i}", str(2 * i)) for i in range(1, 6)]
candidate = [("Q1", "1+1", "2"), ("Q3", "3+3", "6"),
             ("Q4", "4+4", "8"), ("Q4", "4+4", "7"), ("Q6", "6+6", "12")]

def audit(rows):
    groups = defaultdict(list)
    for q, text, output in rows:
        groups[q].append((text, output))
    issues = {"extra": sorted(groups.keys() - manifest.keys())}
    usable = {}
    for q, expected in manifest.items():
        items = groups[q]
        if not items:
            reason = "missing"
        elif len(items) != 1:
            reason = "duplicate"
        elif items[0][0] != expected:
            reason = "changed"
        elif not isinstance(items[0][1], str):
            reason = "invalid"
        else:
            usable[q] = items[0][1]
            continue
        issues.setdefault(reason, []).append(q)
    return usable, issues

old, _ = audit(baseline)
new, issues = audit(candidate)
matched = sorted(old.keys() & new.keys())
print("matched", matched)
for reason in ("missing", "extra", "duplicate"):
    print(reason, issues[reason])
print("coverage", f"{len(matched) / len(manifest):.0%}")
assert matched == ["Q1", "Q3"]
assert audit(candidate[::-1]) == (new, issues)

changed = baseline.copy()
changed[2] = ("Q3", "3+4", "7")
broken = baseline.copy()
broken[4] = ("Q5", "5+5", None)
assert audit(changed)[1]["changed"] == ["Q3"]
assert audit(broken)[1]["invalid"] == ["Q5"]
