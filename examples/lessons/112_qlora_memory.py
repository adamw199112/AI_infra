"""第 112 课 · QLoRA 的基座用了四位量化，显存为何没有缩到四分之一？"""

GIB = 2**30
N = 7_000_000_000

def frozen_bytes(n, four_bit):
    if not four_bit:
        return 2 * n, 0
    codes = (n + 1) // 2
    scales = ((n + 63) // 64) * 2
    return codes, scales

def budget(tokens, four_bit, layers=32, rank=16):
    weights, scales = frozen_bytes(N, four_bit)
    trainable = layers * 2 * rank * (4096 + 4096)
    adapters = trainable * 16
    activations = tokens * 32 * 8 * 4096 * 2
    workspace = 4096 * 4096 * 2 if four_bit else 0
    return weights, scales, adapters, activations, workspace

assert frozen_bytes(65, True) == (33, 4)
assert budget(2048, True) == (
    3_500_000_000, 218_750_000, 128 * 2**20, 4 * GIB, 32 * 2**20
)
savings = set()
for tokens in (512, 1024, 2048, 4096, 8192):
    bf = sum(budget(tokens, False))
    low = sum(budget(tokens, True))
    savings.add(bf - low)
    print(tokens, f"{bf / GIB:.3f}", f"{low / GIB:.3f}", f"{low / bf:.2%}")
assert savings == {10_247_695_568}
