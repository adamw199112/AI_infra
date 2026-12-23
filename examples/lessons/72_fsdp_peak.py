"""第 72 课 · FSDP 常驻状态只有 2 GiB，峰值为什么会到 3.5 GiB？"""

def forward_mib(world, layers, prefetch):
    assert world in (2, 4, 8) and layers in (1, 2, 4, 8)
    params = 2**26
    resident = 8 * params * 16 // world // 2**20
    work = layers * params * 2 // 2**20
    totals = []
    for start in range(0, 8, layers):
        ahead = work if prefetch and start + layers < 8 else 0
        totals.append(resident + 1024 + work + ahead)
    return resident, work, totals

base, full, steps = forward_mib(4, 2, True)
print(base, full, steps)
assert (base, full, steps) == (2048, 256, [3584, 3584, 3584, 3328])
for world in (2, 4, 8):
    for layers in (1, 2, 4, 8):
        peaks = [max(forward_mib(world, layers, flag)[2])
                 for flag in (False, True)]
        print(world, layers, peaks)
        assert peaks[1] - peaks[0] == (128 * layers if layers < 8 else 0)
