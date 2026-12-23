"""第 75 课 · 只保存模型权重，为什么续训第一步就变了？"""

from fractions import Fraction as F

def update(weight, velocity, gradient):
    velocity = F(1, 2) * velocity + gradient
    return weight - F(1, 4) * velocity, velocity

w, v = update(F(1), F(0), F(2))
assert (w, v) == (F(1, 2), 2)
restored = update(w, v, F(1))
cold = update(w, F(0), F(1))
print("restored", *restored)
print("weights only", *cold)
assert restored == (0, 2) and cold == (F(1, 4), 1)
