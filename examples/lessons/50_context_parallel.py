"""第 50 课 · 上下文并行怎样合并不同卡上的注意力？"""

from math import exp, isclose, log

scores = [1000., 1000., 1000. + log(8), 9000., 9000., 9000.]
values = [1., 3., 10., -99., -99., -99.]

def partial(indices, query):
    ids = [j for j in indices if j <= query]
    if not ids:
        return None
    m = max(scores[j] for j in ids)
    weights = [exp(scores[j] - m) for j in ids]
    d = sum(weights)
    out = sum(w * values[j] for j, w in zip(ids, weights)) / d
    return out, m + log(d)

def merge(parts):
    valid = [p for p in parts if p is not None]
    if not valid:
        return None
    a = max(z for out, z in valid)
    mass = [exp(z - a) for out, z in valid]
    return sum(w * p[0] for w, p in zip(mass, valid)) / sum(mass)

blocks = [range(0, 2), range(2, 4), range(4, 6)]
pieces = [partial(block, 2) for block in blocks]
print(pieces, merge(pieces))
assert pieces[2] is None and isclose(merge(pieces), 8.4)
assert merge([None, None]) is None
for q in range(6):
    ref = partial(range(6), q)[0]
    for order in (blocks, blocks[::-1]):
        assert isclose(merge([partial(b, q) for b in order]), ref)
