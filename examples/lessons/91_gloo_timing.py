"""第 91 课 · AllReduce 里等得最久的进程，为什么最早到？"""

def explain(a, b, c, d):
    assert min(b, d) >= max(a, c)
    gap = abs(a - c)
    tail = max(b, d) - max(a, c)
    window = max(b, d) - min(a, c)
    assert window == gap + tail
    return b - a, d - c, gap, tail, window

# Enter and return times in nanoseconds, rank 0 first, then rank 1.
rows = [
    (0, 590314, 88560, 595256),
    (5158275, 5632038, 0, 5626384),
    (0, 5701713, 5203685, 5649694),
]
for row in rows:
    print(*(f"{ns / 1000:.3f}" for ns in explain(*row)))

assert explain(*rows[2]) == (5701713, 446009, 5203685, 498028, 5701713)
