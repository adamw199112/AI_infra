"""第 23 课 · 手写 RMSNorm 与残差融合算子"""

from math import sqrt, isclose
x, r, w = [2.,3.,-1.], [1.,1.,1.], [1.,1.,1.]
z = [a+b for a,b in zip(x,r)]
def norm(divisor):
    scale = 1/sqrt(sum(v*v for v in z)/divisor+1e-5)
    return [v*scale*t for v,t in zip(z,w)]
y, wrong = norm(3), norm(4)
print(y, wrong, wrong[0]/y[0])
assert isclose(sum(v*v for v in y)/3, 1, abs_tol=2e-6)
assert wrong[0] > y[0]
