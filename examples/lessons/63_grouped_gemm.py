"""第 63 课 · Triton GEMM 怎样给输出块重新编号？"""

from itertools import product

def mapping(rows, cols, group):
    result = []
    for p in range(rows * cols):
        block, inner = divmod(p, group * cols)
        first = block * group
        height = min(group, rows - first)
        col, offset = divmod(inner, height)
        result.append((first + offset, col))
    return result

def footprint(coords):
    return len({r for r, c in coords}), len({c for r, c in coords})

for rows, cols, g in product(range(1, 10), range(1, 8), (1, 2, 3, 8, 16)):
    expected = list(product(range(rows), range(cols)))
    assert sorted(mapping(rows, cols, g)) == expected

row = mapping(5, 4, 1)
grouped = mapping(5, 4, 2)
for order in (row, grouped):
    print(order[:4], footprint(order[:4]))
assert footprint(row[:4]) == (1, 4)
assert footprint(grouped[:4]) == (2, 2)
assert grouped[16:] == [(4, j) for j in range(4)]
assert footprint(row) == footprint(grouped) == (5, 4)
