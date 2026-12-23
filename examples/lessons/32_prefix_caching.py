"""第 32 课 · Prefix Caching 与推理性能调优"""

from itertools import takewhile
def reusable(old,new,block=16):
    same = sum(1 for _ in takewhile(lambda pair: pair[0]==pair[1],zip(old,new)))
    limit = min(same,max(0,len(new)-1))
    return limit//block*block
a = list(range(64))
tests = [a, a[:-1]+[99], [99]+a[1:], a+[100]]
hits = [reusable(a,b) for b in tests]
print(hits)
assert hits == [48,48,0,64]
