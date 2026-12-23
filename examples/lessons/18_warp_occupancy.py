"""第 18 课 · 深入理解 Warp 调度与 Occupancy"""

def occupancy(reg):
    t, w = 256, 8
    limits = dict(reg=65536//(t*reg), smem=96//16,
                  warps=64//w, threads=2048//t, blocks=16)
    active = min(limits.values())
    return active*w/64, [k for k,v in limits.items() if v==active]
for r in [64, 48, 40, 32]:
    print(r, occupancy(r))
assert occupancy(64) == (0.5, ["reg"])
assert occupancy(32) == (0.75, ["smem"])
