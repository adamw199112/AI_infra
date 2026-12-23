---
view: article
order: 35
title: 从零实现一个 PyTorch DDP 训练程序
description: 用两进程拟合直线，验证梯度平均、数据划分、全局损失与模型副本一致性。
section: collective
level: 进阶
minutes: 13
---

> 先读 [第 12 课 · 多卡并行](./parallelism.md) 和 [第 33 课 · 图解 Ring AllReduce 的每一轮通信](./ring-allreduce.md)

两个进程各自拿到一半数据，分别计算损失。训练结束后，它们的参数为什么能保持一致？如果每个进程打印的损失不同，是否说明同步失败？先手推一次更新，再跑一个真的双进程训练。

## 每个进程拥有什么

```mermaid
graph LR
    A[初始化进程组] --> B[分发样本] --> C[反向同步梯度] --> D[各自更新参数]
```

普通 DistributedDataParallel 会在各进程维护完整模型副本。初始化时同步必要的状态。分布式采样器负责每个进程的样本索引。前向在本地执行，反向中参数梯度准备好时触发对应桶的通信。默认情形下，同步后各副本拿到相同的平均梯度，再分别运行相同的优化器步骤。

`RANK` 是整个进程组的编号，`LOCAL_RANK` 是节点内编号。单机多 GPU 通常每个进程绑定一张卡。本地 CPU 避免设备依赖，使用 Gloo 演示，NVIDIA 多卡路径改用 NCCL 并在初始化进程组前设置当前 CUDA 设备。

## 实验 · 手算一次反向

模型暂时只保留一个参数 w，预测为 $wx$，损失是每个进程上的平均平方误差。第一份数据 x 为 1、2，第二份为 3、4，目标均为 $3x$。初始 w 为 0，学习率 0.01。

```python
def grad(xs, w=0.):
    return sum(2*(w*x-3*x)*x for x in xs)/len(xs)
left,right = [1.,2.],[3.,4.]
g0,g1 = grad(left),grad(right)
g = (g0+g1)/2
updated = 0.-.01*g
print(g0,g1,g,updated)
assert g == grad(left+right) == -45.
assert abs(updated-.45)<1e-9
assert (grad([1])+grad([2,3,4]))/2 != grad([1,2,3,4])
```

两个局部梯度分别为 −15 和 −75。取平均得到 −45，两个进程均更新到 0.45。局部损失不需要相同。最后一条断言给出了不等长批次的反例，直接平均各进程的均值会把小批次样本权重放大。

## 启动两进程训练

[完整训练程序](https://github.com/adamw199112/AI_infra/blob/main/examples/ddp_train.py) 有 128 个样本，目标改为 $y=3x+2$，模型含斜率与截距。每进程每批 8 个样本，双进程的全局批量是 16。使用已安装 PyTorch 的环境，在仓库根目录任选一种运行方式。

```bash
# CPU，两个本地进程
OMP_NUM_THREADS=1 torchrun --standalone --nproc-per-node=2 examples/ddp_train.py

# 若有两张兼容的 NVIDIA GPU 和 CUDA 版 PyTorch
torchrun --standalone --nproc-per-node=2 examples/ddp_train.py --cuda
```

训练循环中最关键的是下面几行。`sampler.set_epoch` 使不同轮次使用不同但跨进程协调的随机顺序。默认同步路径下，无需再对参数梯度手动做第二次 AllReduce。

```py
for epoch in range(12):
    sampler.set_epoch(epoch)
    for features, labels in batches:
        optimizer.zero_grad(set_to_none=True)
        output = model(features.to(device))
        loss = (output-labels.to(device)).square().mean()
        loss.backward()
        optimizer.step()
```

## 如何验证结果

在 Linux x86-64、Python 3.12、PyTorch 2.8.0+cpu、Gloo 双进程、随机种子 7、学习率 0.1 下运行完整脚本。第 1 轮全局均方误差约 4.12175，第 12 轮约 0.000008。两个副本核对一致，最终斜率约 2.99655，截距约 1.99996。这是 CPU 正确性实验，不能据此推断多卡加速比。

程序把局部损失乘实际样本数，再将损失总和、样本数一起归约。只有打印放在 rank 0 分支里，集合通信由所有进程按相同顺序执行。若某个进程独自提前结束或独自执行 AllReduce，其他进程就可能一直等待。退出时在 finally 中销毁进程组。

[打开Ring AllReduce 模拟器，逐项对照结果 →](../labs/ring.md)

## 自测

**基础题** 改成 4 个进程、每进程 8 个样本，且不累积梯度，每次更新使用多少样本？

::: details 查看推导
全局批量为 32。固定总样本数时，每轮更新次数会变化，比较收敛要同时记录更新步数。
:::

**进阶题** 不同进程的本地有效样本数分别为 2 和 6，如何得到全局样本均值的梯度？

::: details 查看解法
默认 DDP 对两份梯度等权平均。先取得全局有效样本数 8，将各自的损失总和乘 2/8 后再反向。这样通信中的除以 2 正好补偿进程数。还应保证所有进程执行相同次数的集合操作。
:::

## 代码与延伸阅读

- [本课的 Python 练习](https://github.com/adamw199112/AI_infra/blob/main/examples/lessons/35_ddp.py) · 只需 Python 3.10 或更高版本
- [PyTorch DDP 教程](https://docs.pytorch.org/tutorials/intermediate/ddp_tutorial.html)
- [DistributedSampler 文档](https://docs.pytorch.org/docs/stable/data.html#torch.utils.data.distributed.DistributedSampler)
