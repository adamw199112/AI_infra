"""第 22 课 · 手写高性能 Softmax"""

from math import exp, isclose
def padded(xs, pad):
    row = xs + [pad]
    z = [exp(x-max(row)) for x in row]
    return [v/sum(z) for v in z[:-1]]
a = padded([-4,-3,-5], -float("inf"))
b = padded([-4,-3,-5], 0.)
print(a, sum(a), sum(b))
assert isclose(sum(a),1.) and sum(b)<.1
assert a == padded([1000,1001,999], -float("inf"))
