"""第 36 课 · 深入理解 DeepSpeed ZeRO 的三个阶段"""

P = 7_000_000_000
def state_gib(n):
    per_param = [16, 4+12/n, 2+14/n, 16/n]
    return [b*P/2**30 for b in per_param]
for n in [4,8,16]:
    print(n, [round(x,2) for x in state_gib(n)])
ddp,z1,z2,z3 = state_gib(8)
assert z3 < 24 < z2 < z1 < ddp
peak_example = z3 + 6 + 3 + 2.5
print("hypothetical peak GiB",round(peak_example,2))
assert peak_example > 24
