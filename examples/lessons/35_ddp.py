"""第 35 课 · 从零实现一个 PyTorch DDP 训练程序"""

def grad(xs, w=0.):
    return sum(2*(w*x-3*x)*x for x in xs)/len(xs)
left,right = [1.,2.],[3.,4.]
g0,g1 = grad(left),grad(right)
g = (g0+g1)/2
updated = 0.-.01*g
print(g0,g1,g,updated)
assert g == grad(left+right) == -45.
assert abs(updated-.45)<1e-9
assert (grad([1])+grad([2,3,4]))/2 != grad([1,2,3,4])
