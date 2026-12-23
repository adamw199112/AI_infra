"""第 62 课 · 让 CUDA 转置内核正确处理 1,000 × 1,024 的矩阵"""

def verify(h, w, stride):
    written = bytearray(h * w)
    for r0 in range(0, h, 32):
        for c0 in range(0, w, 32):
            shared = {}
            for y in range(8):
                for j in range(0, 32, 8):
                    for x in range(32):
                        r, c = r0 + y + j, c0 + x
                        if r < h and c < w:
                            shared[(y + j) * stride + x] = r * w + c
            for y in range(8):
                for j in range(0, 32, 8):
                    for x in range(32):
                        r, c = c0 + y + j, r0 + x
                        if r < w and c < h:
                            src = shared[x * stride + y + j]
                            assert divmod(src, w) == (c, r)
                            assert not written[r * h + c]
                            written[r * h + c] = 1
    assert all(written)

for h, w in [(1, 1), (1, 33), (33, 1), (32, 32), (35, 37), (1000, 1024)]:
    for stride in (32, 33):
        verify(h, w, stride)
    print(h, w, "OK")
