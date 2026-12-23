"""第 60 课 · 高峰晚到一分钟，预扩容还划算吗？"""

from collections import deque

def scheduled(delay):
    fifo = deque()
    good = done = 0
    for slot in range(1, 11):
        arrivals = 210 if 3 + delay <= slot <= 5 + delay else 90
        fifo.extend([slot] * arrivals)
        ready = 4 if 3 <= slot <= 5 else 2
        for _ in range(min(len(fifo), ready * 60)):
            good += fifo.popleft() == slot
            done += 1
    assert done + len(fifo) == 1260
    return good, len(fifo)

rows = [scheduled(d) for d in (0, 1, 2)]
print(rows)
assert rows == [(1260, 0), (1080, 0), (720, 90)]
