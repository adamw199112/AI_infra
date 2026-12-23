"""第 16 课 · 如何科学地对大模型进行压测？"""

runs = [(1, 20, 20), (2, 38, 38), (4, 65, 63),
        (8, 82, 68), (16, 87, 41)]
eligible = []
for concurrency, total, passed in runs:
    raw = total*64/10
    good = passed*64/10
    print(concurrency, raw, good, round(passed/total, 3))
    if passed/total >= .95:
        eligible.append((good, concurrency))
assert max(eligible) == (403.2, 4)
