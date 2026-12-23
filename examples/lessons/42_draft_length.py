"""第 42 课 · 草稿越长，推理就越快吗？"""

def compare(a,d,c):
    result = []
    for k in range(9):
        output = sum(a**i for i in range(k+1))
        cost = 1+k*(d+c)
        result.append((k,output,cost,output/cost))
    return result
rows = compare(.8,.1,.05)
for row in rows:
    print(*(round(x,4) for x in row))
best = max(rows,key=lambda r:r[-1])
assert best[0]==5 and abs(best[-1]-2.10816)<1e-8
assert max(compare(.3,.4,.1),key=lambda r:r[-1])[0]==0
