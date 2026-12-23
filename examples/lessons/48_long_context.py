"""第 48 课 · 上下文翻倍，哪一部分开销会变成四倍？"""

layers, queries, kv_heads, dim, size = 32, 32, 8, 128, 2
per_token = 2 * layers * kv_heads * dim * size

def pairs(n):
    return n * (n + 1) // 2

for n in (4096, 8192, 16384):
    flops = pairs(n) * layers * queries * 4 * dim
    print(n, pairs(n), round(flops / 1e12, 2), n * per_token // 2**20)

n, t = 8192, 128
extra = n * t + pairs(t)
assert extra == pairs(n + t) - pairs(n) == 1_056_832
assert n * per_token == 2**30
print("extra pairs", extra, "KV MiB", (n + t) * per_token // 2**20)
