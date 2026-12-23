"""第 19 课 · GPU 访存优化实战"""

from collections import defaultdict
def analyze(step, offset=0):
    words = {offset + i*step for i in range(32)}
    banks = defaultdict(set)
    for j in words:
        banks[j%32].add(j)
    return len({j//8 for j in words}), max(map(len,banks.values()))
for s in [0,1,2,8,32,33]:
    print(s, *analyze(s))
assert analyze(1,1) == (5,1)
assert analyze(32) == (32,32)
assert analyze(33) == (32,1)
assert analyze(0) == (1,1)
