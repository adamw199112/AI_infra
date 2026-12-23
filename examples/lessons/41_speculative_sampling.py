"""第 41 课 · 推测采样为什么要在拒绝后补采？"""

from fractions import Fraction as F
p = [F(x,10) for x in (2,5,3)]
q = [F(x,10) for x in (6,3,1)]
shared = [min(a,b) for a,b in zip(p,q)]
reject = 1-sum(shared)
r = [max(a-b,0)/reject for a,b in zip(p,q)]
correct = [x+reject*y for x,y in zip(shared,r)]
wrong = [x+reject*y for x,y in zip(shared,p)]
print("residual",r,"wrong",list(map(float,wrong)))
assert correct==p and wrong!=p
assert wrong[0] == F(28,100)
