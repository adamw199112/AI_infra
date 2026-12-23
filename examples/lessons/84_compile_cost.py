"""第 84 课 · torch.compile 要调用多少次才能收回编译开销？"""

def total(n, eager=120, warm=40, extra=8000, repeat=False):
    charges = 1 + int(repeat and n >= 121)
    return n * eager, n * warm + charges * extra

for n in [100, 101, 120, 121, 160, 200, 201]:
    direct, compiled = total(n, repeat=True)
    print(n, direct, compiled, direct - compiled)

assert total(100) == (12000, 12000)
assert total(160) == (19200, 14400)
assert total(160, repeat=True) == (19200, 22400)
assert total(201, repeat=True) == (24120, 24040)

# The measured case uses integer nanoseconds.
e, w, c = 280440, 91746, 18884768000
n = c // (e - w) + 1
assert (n - 1) * (e - w) <= c < n * (e - w)
print(n, n * (e - w) - c)
