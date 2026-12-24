"""第 120 课 · 每题前两次都至少答对一次，为什么 pass@2 只有 72.22%？"""

from collections import Counter
from fractions import Fraction
from itertools import combinations
from math import comb

trials = {
    "严格": ["1000", "0100", "0000"],
    "规范化": ["1100", "0100", "1100"],
    "结构化": ["1110", "0110", "1100"],
}

def estimate(row, k):
    n, c = len(row), row.count("1")
    if not 1 <= k <= n:
        raise ValueError("需要 1 <= k <= n")
    result = 1 - Fraction(comb(n - c, k), comb(n, k))
    success = sum("1" in group for group in combinations(row, k))
    assert result == Fraction(success, comb(n, k))
    return result

for mode, rows in trials.items():
    scores = [sum(estimate(row, k) for row in rows) / len(rows)
              for k in range(1, 5)]
    print(mode, *(f"{float(score):.2%}" for score in scores))
    if mode == "规范化":
        assert scores[1] == Fraction(13, 18)
        assert all("1" in row[:2] for row in rows)

def vote(answers):
    counts = Counter(a for a in answers if a is not None)
    top = max(counts.values(), default=0)
    winners = [a for a, count in counts.items() if count == top]
    return winners[0] if len(winners) == 1 else None

choices = [["A", "A", "A", "B"], ["A", "B", "B", None],
           ["C", "C", "D", None]]
assert vote(["A", "B", None, None]) is None
assert vote([None] * 4) is None
print("投票", [vote(row) for row in choices])

tokens = [[1, 2, 6, 1], [1, 1, 6, 0], [1, 2, 1, 5]]
total = sum(map(sum, tokens))
print("全部", total, "前两条", sum(sum(row[:2]) for row in tokens),
      "随机两条的期望", total * 2 / 4)
