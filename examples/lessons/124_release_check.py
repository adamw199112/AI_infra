"""第 124 课 · 发布验收实战 · 正确率、尾延迟和预算能同时过关吗？"""

rows = [(420 + 10*i, 12 + 2*((i-1) % 4), 3) for i in range(1, 41)]
rows += [(680 + 20*i, 24 + 4*((i-1) % 4), 4) for i in range(1, 21)]
total = sum(w for _, _, w in rows)
cost = sum(fee*w for _, fee, w in rows) / total
done = 0
for ms, _, w in sorted(rows, key=lambda row: row[0]):
    done += w
    if 100*done >= 95*total:
        print("P95", ms, "ms", done, "/", total)
        break
print("yuan per 1000", cost)
print("within limits", ms <= 900, cost <= 25)
assert (ms, done, total, cost) == (1040, 192, 200, 21)
