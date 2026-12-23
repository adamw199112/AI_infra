"""第 43 课 · CPU 实测，INT4 的正确率相同意味着什么？"""

from math import exp
positions = 25*39
rows = [
    ("FP32", 292864, 921, 0, 0.19625301659107208),
    ("INT4-G16", 64768, 921, 12, 0.20338569581508636),
]
for name, size, correct, changed, nll in rows:
    print(name, size/1024, correct/positions, 1-changed/positions, exp(nll))
assert rows[0][2] == rows[1][2] and rows[1][3] > 0
assert rows[0][1]/rows[1][1] > 4.5
