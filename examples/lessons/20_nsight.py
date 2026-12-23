"""第 20 课 · 用 Nsight Systems 和 Compute 定位瓶颈"""

events = [(1,6), (4,8), (10,14), (14,18)]
merged = []
for start,end in sorted(events):
    if merged and start <= merged[-1][1]:
        merged[-1][1] = max(merged[-1][1], end)
    else:
        merged.append([start,end])
total = sum(b-a for a,b in events)
busy = sum(b-a for a,b in merged)
print(merged, total, busy, 20-busy)
assert (total,busy) == (17,15)
