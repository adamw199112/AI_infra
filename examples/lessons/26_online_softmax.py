"""第 26 课 · Online Softmax 是如何推导出来的？"""

from math import exp, isclose
def state(xs):
    m = max(xs)
    return m, sum(exp(x-m) for x in xs)
def merge(left,right):
    a,s = left
    b,t = right
    m = max(a,b)
    return m, s*exp(a-m)+t*exp(b-m)
x = [1.,2.,0.,4.]
a,b = state(x[:2]), state(x[2:])
m,l = merge(a,b)
p = [exp(v-m)/l for v in x]
print(a,b,m,l,p)
assert isclose(l,state(x)[1]) and isclose(sum(p),1.)
assert isclose(merge(b,a)[1],l)
