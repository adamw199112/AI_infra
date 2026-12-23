"""第 68 课 · 通信时间变短，训练为什么反而更慢？"""

def estimate(k, latency, lag=0):
    assert k in (1, 2, 3, 6) and min(latency, lag) >= 0
    count = 6 // k
    interval = 1000 * k
    duration = latency + 600 * k
    total = lag + interval + duration + (count - 1) * max(interval, duration)
    tail = total - (6000 + lag)
    return count * duration, tail, total

for latency in (200, 800):
    for k in (1, 2, 3, 6):
        print(latency, k, estimate(k, latency))
assert estimate(1, 200) == (4800, 800, 6800)
assert estimate(6, 200) == (3800, 3800, 9800)
assert estimate(2, 800, 1000) == (6000, 2000, 9000)
