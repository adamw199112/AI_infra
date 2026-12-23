"""第 59 课 · GPU 账单更低，每千次按时交付却更贵？"""

from fractions import Fraction
arrivals = [90, 90, 210, 210, 210, 90, 90, 90, 90, 90]

def account(ready, paid):
    queue = good = 0
    for count, replicas in zip(arrivals, ready, strict=True):
        capacity = replicas * 60
        good += min(count, max(0, capacity - queue))
        queue = max(0, queue + count - capacity)
    assert queue == 0 and good > 0
    bill = Fraction(sum(paid) * 2 * 30 * 3, 3600)
    per_k = bill * 1000 / good
    per_million = bill * 10**6 / (200 * good)
    print(good, float(bill), round(float(per_k), 3), round(float(per_million), 3))
    return bill, per_k

a = account([2]*5 + [3] + [4]*4, [2]*3 + [3] + [4]*6)
b = account([4]*10, [4]*10)
assert a[0] < b[0] and a[1] > b[1]
