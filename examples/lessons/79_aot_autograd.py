"""第 79 课 · AOTAutograd 要给反向图留下什么？"""

x = [-1.0, -0.5, 0.0, 0.5]
dy = [-2, 3, -4, 5]
du = [0.25] * len(x)
y = [max(2*t + 1, 0) for t in x]
blocked = [t <= 0 for t in y]

def vjp(mask, extra):
    return [2 * ((0 if stop else g) + h)
            for stop, g, h in zip(mask, dy, extra, strict=True)]

saved = vjp(blocked, du)
recomputed = vjp([2*t + 1 <= 0 for t in x], du)
assert saved == recomputed == [0.5, 0.5, -7.5, 10.5]
assert vjp(blocked, [0]*4) == [0, 0, -8, 10]

def loss(t, i):
    return dy[i] * max(2*t + 1, 0) + du[i] * (2*t)

eps = 2**-12
for i, t in enumerate(x):
    slope = (loss(t+eps, i) - loss(t-eps, i)) / (2*eps)
    print(i, saved[i], slope)
    if t != -0.5:
        assert slope == saved[i]
    else:
        assert slope == 3.5 and saved[i] == 0.5
