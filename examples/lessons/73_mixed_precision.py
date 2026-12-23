"""第 73 课 · FP16 和 BF16 都占两字节，训练时怎么选？"""

from math import frexp, ldexp
from struct import pack, unpack

def fp16(x):
    return unpack(">e", pack(">e", x))[0]

def bf16(x):
    assert 2**-126 <= x <= 2**120
    _, exponent = frexp(x)
    step = ldexp(1.0, exponent - 8)
    return round(x / step) * step

delta = 2**-10
for x in (1 + delta, 2**-25, 65505.0):
    print(x, fp16(x), bf16(x))
assert fp16(1 + delta) == 1 + delta and bf16(1 + delta) == 1
assert fp16(2**-25) == 0 and bf16(2**-25) == 2**-25
assert fp16(65505.0) == 65504.0

narrow = wide = 1.0
for _ in range(16):
    narrow = bf16(narrow + delta)
    wide += delta
print(narrow, bf16(wide))
assert narrow == 1 and bf16(wide) == 1.015625
