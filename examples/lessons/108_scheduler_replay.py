"""第 108 课 · 作业回放实战 · 同样 21 分钟跑完，哪种调度更合适？"""

# id, arrival, cards, duration, start
jobs = [
    ("A1", 0, 2, 10, 0), ("A2", 0, 2, 12, 0),
    ("A3", 0, 2, 8, 0), ("A4", 0, 2, 6, 0),
    ("A5", 1, 2, 5, 10), ("B1", 2, 2, 3, 6),
    ("B2", 2, 2, 5, 8), ("B3", 2, 1, 2, 9),
    ("A6", 3, 2, 4, 12), ("A7", 4, 1, 7, 13),
    ("B4", 5, 1, 3, 9), ("B5", 6, 2, 4, 12),
    ("A8", 7, 2, 6, 15),
]
finish = max(s + d for _, _, _, d, s in jobs)
usage = [sum(g for _, _, g, d, s in jobs if s <= t < s + d)
         for t in range(finish)]
assert max(usage) <= 8
assert sum(usage) == sum(g * d for _, _, g, d, _ in jobs) == 138
for team in ("A", "B"):
    waits = [s - a for name, a, _, _, s in jobs if name[0] == team]
    assert min(waits) >= 0
    print(team, "max wait", max(waits))
print("finish", finish, "occupancy", f"{sum(usage) / (8 * finish):.2%}")
