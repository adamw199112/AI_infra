"""第 74 课 · 梯度累积时，哪一次溢出会让整步跳过？"""

peaks = [12, 24, 80, 18, 16, 140, 20, 10]

def replay(scale=512, interval=2):
    streak = updates = 0
    rows = []
    for i, peak in enumerate(peaks, 1):
        before = scale
        product = peak * before
        skip = product > 65504
        if skip:
            scale //= 2
            streak = 0
        else:
            updates += 1
            streak += 1
            if streak == interval:
                scale *= 2
                streak = 0
        rows.append((i, peak, before, product, skip, scale, updates, streak))
    return rows

rows = replay()
for row in rows:
    print(*row)
assert [r[0] for r in rows if r[4]] == [3, 6]
assert rows[-1][5:] == (1024, 6, 0)
assert replay(128, 4)[-1][6] == 8
