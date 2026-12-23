"""第 90 课 · nccl-tests 的两列带宽，哪一列能用来估算耗时？"""

rows = [
    (4096, (20.00, 0.20, 0.36, 0), (19.00, 0.22, 0.38, 0)),
    (524288, (80.00, 6.55, 11.47, 0), (82.00, 6.39, 11.19, 0)),
    (67108864, (6553.60, 10.24, 17.92, 0), (6400.00, 10.49, 18.35, 0)),
]

def compare(records, ranks):
    for size, out, inside in records:
        if out[3] != 0 or inside[3] != 0:
            raise ValueError(f"{size} B 未通过双侧校验")
    factor = 2 * (ranks - 1) / ranks
    for size, out, inside in records:
        for us, alg, bus, _ in (out, inside):
            exact = size / (us * 1000)
            assert round(exact, 2) == alg
            assert round(exact * factor, 2) == bus
        print(size, f"原地减异地 {inside[0] - out[0]:+.2f} us")

compare(rows, 8)
for flag in (1, "N/A"):
    try:
        compare([(4096, rows[0][1], (19.00, 0.22, 0.38, flag))], 8)
    except ValueError as err:
        print(flag, err)
    else:
        raise AssertionError("未拦截异常校验列")
