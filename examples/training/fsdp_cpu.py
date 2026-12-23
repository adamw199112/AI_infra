"""Lesson 71. OMP_NUM_THREADS=1 torchrun --standalone --nproc-per-node=2 examples/training/fsdp_cpu.py"""
import torch
from torch import nn, distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from torch.distributed.tensor import DTensor


def train_step():
    assert dist.get_world_size() == 2
    mesh = init_device_mesh("cpu", (2,))
    torch.manual_seed(71)
    model = nn.Sequential(*(
        nn.Sequential(nn.Linear(16, 16, bias=False),
                      nn.Linear(16, 16, bias=False)) for _ in range(4)
    ))
    policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16,
                                  reduce_dtype=torch.float32)
    for group in model:
        fully_shard(group, mesh=mesh, mp_policy=policy, reshard_after_forward=True)
    fully_shard(model, mesh=mesh, mp_policy=policy, reshard_after_forward=True)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    rank = dist.get_rank()
    layer = model[0][0]
    w = layer.weight
    assert isinstance(w, DTensor) and w.dtype == torch.float32
    before = w.to_local().detach().clone()
    assert tuple(before.shape) == (8, 16)

    # Observe inside the group, after its own pre-forward hook has run.
    seen = []

    def observe(mod, inputs):
        seen.append((tuple(mod.weight.shape), mod.weight.dtype))

    handle = layer.register_forward_pre_hook(observe)
    torch.manual_seed(400 + rank)
    x = torch.randn(4, 16)
    opt.zero_grad(set_to_none=True)
    loss = model(x).float().square().mean()
    handle.remove()
    assert seen == [((16, 16), torch.bfloat16)]
    assert layer.weight is w
    loss.backward()
    grad = w.grad.to_local()
    assert grad.shape == before.shape and grad.dtype == torch.float32
    assert torch.isfinite(grad).all()
    opt.step()
    assert not torch.equal(before, w.to_local())
    for key in ("exp_avg", "exp_avg_sq"):
        moment = opt.state[w][key]
        assert isinstance(moment, DTensor) and moment.dtype == torch.float32
        assert moment.to_local().shape == before.shape
    print(rank, "local", tuple(before.shape), "forward", seen[0],
          "grad", tuple(grad.shape), grad.dtype, "updated")


if __name__ == "__main__":
    dist.init_process_group("gloo")
    try:
        train_step()
    finally:
        dist.destroy_process_group()
