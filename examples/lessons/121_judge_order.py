"""第 121 课 · 把两个答案调换顺序，裁判还选同一个吗？"""

from collections import Counter

votes = ["LR", "RL", "RL", "LL", "RR", "TT", "RT", "XL"]

def decode(code, swapped):
    left, right = ("B", "A") if swapped else ("A", "B")
    return {"L": left, "R": right, "T": "T"}.get(code, "X")

def category(first, second):
    if "X" in (first, second):
        return "invalid"
    if first == second:
        return "tie" if first == "T" else "stable"
    return "mixed" if "T" in (first, second) else "flip"

counts = Counter()
review = []
for q, (a, b) in enumerate(votes, 1):
    first, second = decode(a, False), decode(b, True)
    kind = category(first, second)
    counts[kind] += 1
    if kind in ("flip", "mixed", "invalid"):
        review.append(q)
    print(q, first, second, kind)

print(dict(counts))
print("review", review)
assert counts == {"stable": 3, "flip": 2, "tie": 1, "mixed": 1, "invalid": 1}
assert review == [4, 5, 7, 8]
