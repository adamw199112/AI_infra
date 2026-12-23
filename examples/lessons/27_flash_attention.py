"""第 27 课 · 图解 FlashAttention 的核心原理"""

from math import exp, isclose
s = [1,2,0,4,3,-1,5,2]
v = [2,4,6,8,3,7,1,5]
m,l,u = -float("inf"),0.,0.
for k in range(0,len(s),2):
    new = max(m,*s[k:k+2])
    alpha = exp(m-new)
    p = [exp(x-new) for x in s[k:k+2]]
    u = alpha*u + sum(w*y for w,y in zip(p,v[k:k+2]))
    l = alpha*l + sum(p)
    m = new
    print(m,round(l,4),round(u,4),round(u/l,4))
w = [exp(x-max(s)) for x in s]
ref = sum(x*y for x,y in zip(w,v))/sum(w)
assert isclose(u/l,ref)
