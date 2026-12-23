"""第 38 课 · 一个离群值怎样改变整组权重？"""

from math import isclose
w = [.15,-.4,.82,-1.1,.55,-.62,.26,6.]
def measure(bits, group):
    limit = 2**(bits-1)-1
    out = []
    for i in range(0,len(w),group):
        part = w[i:i+group]
        s = max(map(abs,part))/limit or 1.
        out += [round(x/s)*s for x in part]
    mse = sum((x-y)**2 for x,y in zip(w,out))/len(w)
    return len(w)*bits//8 + 2*len(w)//group, mse, out
for bits in (4,8):
    for g in (8,4,2):
        print(bits,g,measure(bits,g)[:2])
assert isclose(measure(4,8)[1],.05762908163265306)
assert measure(4,8)[2].count(0) == 3
