"""第 17 课 · 从零编写第一个 CUDA Kernel"""

n, block = 1003, 256
hits = [0]*n
c = [None]*n
grid = (n+block-1)//block
for b in range(grid):
    for t in range(block):
        i = b*block+t
        if i < n:
            hits[i] += 1
            c[i] = i+2
assert min(hits) == max(hits) == 1
assert c == [i+2 for i in range(n)]
print(grid, grid*block-n, c[-1])
