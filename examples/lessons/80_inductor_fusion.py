"""第 80 课 · TorchInductor 如何把三个算子变成一个循环？"""

from itertools import product

def traffic(cut_mul, cut_add, extra, n=262144):
    reads, writes = ["x"], ["y"]
    if cut_mul:
        reads.append("u")
    if cut_mul or extra:
        writes.append("u")
    if cut_add:
        writes.append("v")
        reads.append("v")
    size = (len(reads) + len(writes)) * n * 4
    return reads, writes, size

for mul, add in product((False, True), repeat=2):
    for extra in (False, True):
        reads, writes, size = traffic(mul, add, extra)
        print(mul, add, extra, reads, writes, size / 2**20)
assert traffic(False, False, False)[2] == 2 * 2**20
assert traffic(False, False, True)[2] == 3 * 2**20
assert traffic(False, True, True)[2] == 5 * 2**20
assert traffic(True, True, True)[2] == 6 * 2**20
