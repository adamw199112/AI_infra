"""第 39 课 · 读懂 GPTQ 和 AWQ 的优化目标"""

from math import isclose
def dot(a,b):
    return sum(x*y for x,y in zip(a,b))
def q4(w):
    scale = max(map(abs,w))/7 or 1.
    return [round(x/scale)*scale for x in w]
w, x = [1.,.1], [1.,30.]
base = dot(w,x)
for factor in (1,2,5,10,20):
    scaled = [w[0],w[1]*factor]
    adjusted = [x[0],x[1]/factor]
    assert isclose(dot(scaled,adjusted),base)
    y = dot(q4(scaled),adjusted)
    print(factor,round(y,5),round(abs(y-base),5))
assert isclose(dot(q4([1.,1.]),[1.,3.]),4.)
