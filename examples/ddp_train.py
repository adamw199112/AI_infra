"""Lesson 35. torchrun --standalone --nproc-per-node=2 examples/ddp_train.py [--cuda]"""
import argparse
import os

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler, TensorDataset


def train(cuda):
    local = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda", local) if cuda else torch.device("cpu")
    if cuda:
        torch.cuda.set_device(local)
    dist.init_process_group("nccl" if cuda else "gloo")
    try:
        rank, world = dist.get_rank(), dist.get_world_size()
        torch.manual_seed(7)
        x = torch.linspace(-1, 1, 128).view(-1, 1)
        dataset = TensorDataset(x, 3*x + 2)
        sampler = DistributedSampler(dataset, seed=7, shuffle=True, drop_last=True)
        batches = DataLoader(dataset, batch_size=8, sampler=sampler, drop_last=True)
        if not len(batches):
            raise ValueError("Use at most 16 processes for this example")
        model = DDP(torch.nn.Linear(1, 1).to(device),
                    device_ids=[local] if cuda else None)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        for epoch in range(12):
            sampler.set_epoch(epoch)
            totals = torch.zeros(2, device=device)
            for features, labels in batches:
                optimizer.zero_grad(set_to_none=True)
                output = model(features.to(device))
                loss = (output-labels.to(device)).square().mean()
                loss.backward()
                optimizer.step()
                totals[0] += loss.detach() * len(labels)
                totals[1] += len(labels)
            dist.all_reduce(totals)
            if rank == 0 and epoch in [0, 11]:
                print("epoch", epoch, "global mse", (totals[0]/totals[1]).item())
        params = torch.cat([p.detach().flatten() for p in model.parameters()])
        replicas = [torch.empty_like(params) for _ in range(world)]
        dist.all_gather(replicas, params)
        for copy in replicas:
            torch.testing.assert_close(copy, params)
        if world == 2:
            torch.testing.assert_close(params, params.new_tensor([3., 2.]), atol=.02, rtol=0.)
        if rank == 0:
            print("replicas agree", world, params.tolist())
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cuda", action="store_true")
    train(parser.parse_args().cuda)
