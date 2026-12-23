"""第 13 课 · 如何读懂一份 LLM 性能测试报告？"""

from math import ceil
rows = [(0, 100, 300, 5), (20, 160, 360, 3),
        (40, 120, 120, 1), (50, 950, 1050, 3)]
waits = sorted(f-s for s, f, e, n in rows)
p99 = waits[ceil(.99 * len(waits))-1]
tpot = [(e-f)/(n-1) for s, f, e, n in rows if n > 1]
window = max(r[2] for r in rows) - min(r[0] for r in rows)
rate = 1000 * sum(r[3] for r in rows) / window
print(waits, p99, tpot, round(rate, 2))
assert (p99, tpot, round(rate, 2)) == (900, [50, 100, 50], 11.43)
