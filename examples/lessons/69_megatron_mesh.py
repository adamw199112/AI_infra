"""第 69 课 · Megatron-Core 怎样给 16 个 rank 分通信组？"""

from itertools import product

def mesh(tp, pp):
    assert 16 % (tp * pp) == 0
    dp = 16 // (tp * pp)
    groups = [{}, {}, {}]
    for r in range(16):
        q, t = divmod(r, tp)
        p, d = divmod(q, dp)
        assert r == t + tp * (d + dp * p)
        for table, key in zip(groups, [(d, p), (t, p), (t, d)]):
            table.setdefault(key, []).append(r)
    for table, size in zip(groups, [tp, dp, pp]):
        assert len(table) == 16 // size
        assert all(len(g) == size for g in table.values())
        assert sorted(r for g in table.values() for r in g) == list(range(16))
    return groups

def peers(groups, rank):
    return [next(g for g in table.values() if rank in g) for table in groups]

for tp, pp in product((1, 2, 4), repeat=2):
    groups = mesh(tp, pp)
    print(tp, pp, peers(groups, 5))
    for r in range(16):
        a, b, c = map(set, peers(groups, r))
        assert a & b == a & c == b & c == {r}

assert peers(mesh(2, 2), 5) == [[4, 5], [1, 3, 5, 7], [5, 13]]
