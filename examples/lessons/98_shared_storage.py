"""第 98 课 · 带宽需求只有标称值的一半，八台训练机为什么还要等数据？"""

def budget(nodes, k, bandwidth=2048, requests=2048):
    demand = 512 * nodes
    need_mib = demand / 4
    need_requests = demand / k
    by_bytes = bandwidth * 4
    by_requests = requests * k
    capacity = min(by_bytes, by_requests)
    if by_bytes == by_requests:
        limit = "两者相同"
    else:
        limit = "带宽" if by_bytes < by_requests else "请求数"
    return (demand, need_mib, need_requests, capacity,
            min(demand, capacity), limit, capacity // 512)

for n, k in [(8, 1), (8, 4), (16, 4), (32, 4), (32, 16)]:
    print(n, k, budget(n, k))

assert budget(8, 1) == (4096, 1024, 4096, 2048, 2048, "请求数", 4)
assert budget(8, 4)[3:] == (8192, 4096, "两者相同", 16)
assert budget(32, 16, bandwidth=4096)[3:] == (16384, 16384, "带宽", 32)
assert budget(8, 1, requests=4096)[4] == 4096
