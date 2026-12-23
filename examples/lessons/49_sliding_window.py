"""第 49 课 · 滑动窗口怎样改变可见范围和缓存容量？"""

def visible(n, w):
    slots = [None] * w
    for i in range(n):
        slots[i % w] = i
        keys = range(max(0, i - w + 1), i + 1)
        assert [slots[j % w] for j in keys] == list(keys)
        yield list(keys)

assert list(visible(6, 4))[-1] == [2, 3, 4, 5]

def pairs(n, w):
    m = min(n, w)
    return m * (m + 1) // 2 + (n - m) * m

for w in (1, 4, 6, 10):
    assert pairs(6, w) == sum(map(len, visible(6, w)))

n, w, layers = 8192, 1024, 32
for g in (0, 8, 32):
    count = g * pairs(n, n) + (layers - g) * pairs(n, w)
    slots = g * n + (layers - g) * min(n, w)
    cache = slots * 2 * 8 * 128 * 2
    print(g, count, round(count / (layers * pairs(n, n)), 4), cache // 2**20)
    if g == 8:
        assert cache == 352 * 2**20 and count == 457_224_192
