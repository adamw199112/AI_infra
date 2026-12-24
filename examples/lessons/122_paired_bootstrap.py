"""第 122 课 · 正确率涨了两个百分点，证据够吗？"""

pairs = [(1, 1)] * 60 + [(0, 1)] * 12 + [(1, 0)] * 10 + [(0, 0)] * 18
delta = [b - a for a, b in pairs]

def bootstrap(width, seed):
    assert width in (1, 5)
    units = [sum(delta[i:i + width]) for i in range(0, len(delta), width)]
    n = len(units)
    state = seed
    draws = []
    for _ in range(2000):
        total = 0
        for _ in range(n):
            state = (1664525 * state + 1013904223) % (2**32)
            index = state * n // (2**32)
            total += units[index]
        draws.append(100 * total / len(delta))
    first = draws[0]
    draws.sort()
    return first, draws[49], draws[1949]

print("A B", *(sum(column) for column in zip(*pairs)))
print("seed question(first, low, high) group(first, low, high)")
for seed in (42, 7, 2026):
    print(seed, bootstrap(1, seed), bootstrap(5, seed))
assert len(pairs) == 100 and sum(delta) == 2
assert sum(delta[70:75]) == -1
assert bootstrap(5, 42) == (5, -15, 20)
