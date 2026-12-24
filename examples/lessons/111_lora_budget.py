"""第 111 课 · LoRA 只更新两个小矩阵，究竟省了哪几份显存？"""

def mv(matrix, vector):
    return [sum(a * b for a, b in zip(row, vector, strict=True))
            for row in matrix]

w = [[1, 1, 0], [0, 1, 1]]
x = [2, -1, 3]
a, b = [[1, 0, -1]], [[2], [-3]]
base, delta = mv(w, x), mv(b, mv(a, x))
y = [u + v for u, v in zip(base, delta, strict=True)]
assert y == [-1, 5]
print("原始", base, "增量", delta, "输出", y)

def budget(layers, rank, tokens):
    trainable = layers * 2 * rank * (4096 + 4096)
    frozen = 7_000_000_000 * 2
    state = trainable * (2 + 2 + 4 + 4 + 4)
    activations = 1 * tokens * 32 * 8 * 4096 * 2
    return trainable, state, activations, frozen + state + activations

for config in [(32, 16, 2048), (16, 16, 2048),
               (32, 8, 2048), (32, 16, 1024)]:
    count, state, acts, total = budget(*config)
    print(config, count, f"{state // 2**20} MiB",
          f"{acts / 2**30:.2f} GiB", f"{total / 2**30:.3f} GiB")

assert budget(32, 16, 2048)[:3] == (8_388_608, 128 * 2**20, 4 * 2**30)
assert budget(16, 16, 2048) == budget(32, 8, 2048)
