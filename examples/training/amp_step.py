"""CPU AMP correctness exercise for lessons 73–74. Tested on PyTorch 2.8.

BF16 normally does not need a loss scaler. Here we enable one deliberately
and inject an infinite gradient to exercise the skipped-update path.
"""
from math import isclose

import torch
from torch import nn


def main():
    torch.set_num_threads(1)
    model = nn.Linear(1, 1, bias=False, dtype=torch.float32, device="cpu")
    nn.init.ones_(model.weight)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.125)
    scaler = torch.amp.GradScaler("cpu", init_scale=512.0, growth_interval=2)
    samples = torch.tensor([[1.0], [2.0]], dtype=torch.float32, device="cpu")
    calls = []
    optimizer.register_step_post_hook(lambda *_: calls.append(True))

    print("attempt scale unscaled_norm clipped_norm updated weight next_scale")
    for attempt in range(1, 5):
        optimizer.zero_grad(set_to_none=True)
        before = model.weight.item()
        previous_calls = len(calls)
        scale = scaler.get_scale()

        # The two microbatches have equal sizes. Average the loss over both.
        for x in samples.split(1):
            with torch.autocast("cpu", dtype=torch.bfloat16):
                output = model(x)
                loss = output.float().square().mean() / len(samples)
            assert output.dtype == torch.bfloat16 and loss.dtype == torch.float32
            scaler.scale(loss).backward()
            assert scaler.get_scale() == scale

        grad = model.weight.grad
        assert grad.dtype == torch.float32
        # d/dw mean((w*x)^2) = 5*w. Use the BF16 weight seen by the forward
        # pass, since clipping can leave tiny residuals in the FP32 parameter.
        expected = 5 * model.weight.detach().bfloat16().item()
        assert isclose(grad.item(), scale * expected, abs_tol=1e-5)
        if attempt == 2:
            grad.fill_(float("inf"))  # Inject before the scaler checks gradients.

        scaler.unscale_(optimizer)
        norm = grad.norm().item()
        if torch.isfinite(grad).all():
            assert isclose(norm, expected, abs_tol=1e-6)
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            clipped = grad.norm().item()
            assert isclose(clipped, 2.0, abs_tol=1e-6)
            display = f"{clipped:.2f}"
        else:
            display = "-"

        scaler.step(optimizer)
        scaler.update()
        updated = len(calls) > previous_calls
        after = model.weight.item()
        assert updated == (attempt != 2)
        assert isclose(after, before - (0.25 if updated else 0), abs_tol=1e-6)
        assert scaler.get_scale() == (512, 256, 256, 512)[attempt - 1]
        print(attempt, int(scale), f"{norm:.2f}", display, int(updated),
              f"{after:.2f}", int(scaler.get_scale()))
    assert len(calls) == 3


if __name__ == "__main__":
    main()
