"""第 83 课 · 编译前后输出相同，梯度也一定相同吗？"""

from math import isfinite

def close(actual, reference, atol=1e-6, rtol=1e-5):
    return (isfinite(actual) and isfinite(reference)
            and abs(actual - reference) <= atol + rtol * abs(reference))

def value_and_vjp(x, weight, use_clamp):
    z = 2 * x + 1
    active = z >= 0 if use_clamp else z > 0
    return max(z, 0), 2 * weight if active else 0

xs = [-0.75, -0.5, -0.25]
for weight, x in enumerate(xs, start=1):
    y, grad = value_and_vjp(x, weight, False)
    other, other_grad = value_and_vjp(x, weight, True)
    assert close(other, y)
    print(x, y, grad, other_grad)
    assert close(other_grad, grad) == (x != -0.5)

assert close(1000.005, 1000)
assert not close(0.005, 0)
assert not close(float("nan"), 0)
