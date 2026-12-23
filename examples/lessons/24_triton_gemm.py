"""第 24 课 · 手写 Triton 矩阵乘法"""

M,N,K,T = 3,5,7,2
a = [[i+t for t in range(K)] for i in range(M)]
b = [[t-j for j in range(N)] for t in range(K)]
c = [[0]*N for _ in range(M)]
for r in range(0,M,T):
    for s in range(0,N,T):
        for k in range(0,K,T):
            for i in range(r,min(M,r+T)):
                for j in range(s,min(N,s+T)):
                    c[i][j] += sum(a[i][t]*b[t][j] for t in range(k,min(K,k+T)))
ref = [[sum(x*y for x,y in zip(row,col)) for col in zip(*b)] for row in a]
assert c == ref
print(c[0][0], c[-1][-1])
