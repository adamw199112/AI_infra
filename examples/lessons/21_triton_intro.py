"""第 21 课 · Triton 入门，用 Python 写第一个 GPU 算子"""

n, width = 1003, 256
seen = []
for p in range((n+width-1)//width):
    idx = [p*width+j for j in range(width)]
    valid = [i for i in idx if i<n]
    print(p, valid[0], valid[-1], len(valid))
    seen.extend(valid)
assert seen == list(range(n))
assert len(valid) == 235
