"""第 61 课 · 如何用 Warp Shuffle 把 1,003 个数加成一个数？"""

def warp(values):
    assert len(values) == 32
    for d in (16, 8, 4, 2, 1):
        values = [values[i] + values[i + d] for i in range(d)]
    return values[0]

def block(values):
    assert 0 < len(values) <= 256
    padded = values + [0] * (256 - len(values))
    partial = [warp(padded[i:i+32]) for i in range(0, 256, 32)]
    return warp(partial + [0] * 24)

def one_pass(values):
    return [block(values[i:i+256]) for i in range(0, len(values), 256)]

for n in (0, 1, 31, 32, 33, 255, 256, 257, 1003, 65537):
    data = list(range(1, n + 1))
    while len(data) > 1:
        data = one_pass(data)
        if n == 1003:
            print(data)
    total = data[0] if data else 0
    assert total == n * (n + 1) // 2
