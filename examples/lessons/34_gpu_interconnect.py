"""第 34 课 · NCCL、NVLink、PCIe 与 RDMA 怎么配合？"""

def estimate(size,n,latency_us,gbps):
    factor = 2*(n-1)/n
    seconds = 2*(n-1)*latency_us*1e-6 + size*factor/(gbps*1e9)
    alg = size/seconds/1e9
    return seconds*1e3, alg, alg*factor
for size in [4096, 256*2**20]:
    for latency,bw in [(2,100),(6,25)]:
        print(size, [round(x,4) for x in estimate(size,4,latency,bw)])
ms,alg,bus = estimate(256*2**20,4,6,25)
assert 16 < ms < 17 and bus < 25
