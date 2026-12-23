"""第 25 课 · 从零实现标准 Attention"""

from math import exp, sqrt, isclose
q = k = [[1.,0.],[0.,1.]]
v = [[2.,4.],[10.,20.]]
out = []
for i, query in enumerate(q):
    s = [sum(x*y for x,y in zip(query,key))/sqrt(2)
         for key in k[:i+1]]
    z = [exp(t-max(s)) for t in s]
    p = [t/sum(z) for t in z]
    out.append([sum(w*row[d] for w,row in zip(p,v)) for d in range(2)])
    assert isclose(sum(p),1.)
print(out)
assert out[0] == v[0] and 7 < out[1][0] < 8
