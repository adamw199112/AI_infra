"""第 67 课 · DDP 梯度桶怎样让通信与计算重叠？"""

ready_us = [1000, 2000, 3000, 4000, 5000, 6000]
bucket = 2
free = busy = 0
rows = []
for i in range(0, len(ready_us), bucket):
    group = ready_us[i:i + bucket]
    ready = max(group)
    start = max(ready, free)
    duration = 200 + 600 * len(group)
    free = start + duration
    busy += duration
    rows.append((ready, start, free))
tail = free - ready_us[-1]
print(rows)
print("comm, tail, hidden (us)", busy, tail, busy - tail)
assert rows == [(2000, 2000, 3400), (4000, 4000, 5400), (6000, 6000, 7400)]
assert (busy, tail, busy - tail) == (4200, 1400, 2800)
