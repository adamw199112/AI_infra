"""第 66 课 · 怎样用 Nsight Compute 检验转置的访存假设？"""

def stores(height, width):
    # Aligned FP32 rows, width divisible by 32, height divisible by 8.
    assert width % 32 == height % 8 == 0
    naive_requests = height * (width // 32)
    naive_sectors = 32 * naive_requests
    full, tail = divmod(height, 32)
    tiled_requests = width * (full + int(tail > 0))
    tiled_sectors = width * (4 * full + tail // 8)
    return (naive_requests, naive_sectors), (tiled_requests, tiled_sectors)

for h in (1000, 1024):
    for requests, sectors in stores(h, 1024):
        print(h, requests, sectors, sectors / requests)
assert stores(1000, 1024)[1] == (32768, 128000)
assert stores(1024, 1024)[1] == (32768, 131072)
