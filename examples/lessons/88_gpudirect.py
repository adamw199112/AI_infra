"""第 88 课 · GPUDirect RDMA 一定比主机中转快吗？"""

from fractions import Fraction

def compare(n):
    def duration(rate):
        return 2 + Fraction(16000, n * rate)
    stages = [duration(25), duration(20), duration(25)]
    host = sum(stages) + (n - 1) * max(stages)
    return host, n * duration(20), n * duration(12)

counts = [1, 2, 4, 8, 16, 32, 64]
for n in counts:
    print(n, *(round(float(t), 3) for t in compare(n)))
assert compare(4) == (1132, 808, Fraction(4024, 3))
assert min(counts, key=lambda n: compare(n)[0]) == 32
assert compare(2)[2] < compare(2)[0]
assert compare(4)[2] > compare(4)[0]
