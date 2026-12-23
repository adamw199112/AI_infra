"""第 28 课 · 用 Triton 手写简化版 FlashAttention"""

n, width = 35, 32
out = []
for i in range(n):
    u, l = 0., 0
    for k in range(0,n,width):
        for j in range(k,k+width):
            if j < n and j <= i:
                u += j+1
                l += 1
    out.append(u/l)
print(out[0],out[31],out[32],out[-1])
assert out == [(i+2)/2 for i in range(n)]
