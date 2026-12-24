---
view: article
order: 101
title: 训练作业提交后，第一批数据为什么迟迟没跑起来？
description: 给同一个双卡训练入口写 Kubernetes Job 和 Slurm 提交脚本，用七个时间点区分等待资源、启动进程和训练耗时。
section: batch-jobs
level: 进阶
minutes: 16
---

> 先读 [第 35 课 · 从零实现一个 PyTorch DDP 训练程序](./ddp.md) 和 [第 53 课 · 集群还空着两张 GPU，为什么 Pod 一直 Pending？](./gpu-scheduling.md)

两次训练都在提交后第 330 秒拿到第一批数据。一次只等了 30 秒就选好节点，另一次等了 180 秒才分到资源。要缩短这五分半，应该增加 GPU、提前准备镜像，还是去查训练程序？

第 53 课研究一个 Pod 能否放进某个节点。这次沿着一个有结束条件的批处理作业往前看，找出它何时获得调度机会，往后看，确认它启动了几个进程、做了哪些工作、最后是否成功。

```mermaid
graph TD
    A[提交双卡训练] --> B[由 Job 创建 Pod]
    A --> C[由 Slurm 分配资源]
    B --> D[选定节点并启动容器]
    C --> E[批脚本启动作业步骤]
    D --> F[运行同一训练入口]
    E --> F
```

## 先确定谁负责启动两个进程

沿用[第 35 课的训练程序](https://github.com/adamw199112/AI_infra/blob/main/examples/ddp_train.py)。训练在一台机器上用两张独占 GPU，跑完 12 轮后校验两个副本的参数并退出。命令中的 `torchrun` 启动一次，`--nproc-per-node=2` 让它派生两个训练进程。每个进程按 `LOCAL_RANK` 选一张可见的卡。

下面给出两种独立的提交方式。它们都假设已经准备好与驱动兼容的 CUDA 版 PyTorch 和 NCCL。提交示例会申请真实资源，文中的计时练习无需集群。

## Kubernetes 从 Job 创建 Pod

把下面的清单保存为 `train-job.yaml`。镜像地址是占位符，使用时需要替换成包含仓库代码和训练环境的镜像，工作目录也要与镜像一致。假设集群已通过设备插件提供 `nvidia.com/gpu`。

```yaml
apiVersion: batch/v1
kind: Job
metadata:
  name: ddp-demo
spec:
  completions: 1
  parallelism: 1
  backoffLimit: 0
  template:
    spec:
      restartPolicy: Never
      containers:
        - name: train
          image: registry.example.com/ai-infra:train-v1
          workingDir: /opt/AI_infra
          command: ["torchrun"]
          args: ["--standalone", "--nproc-per-node=2", "examples/ddp_train.py", "--cuda"]
          resources:
            limits:
              nvidia.com/gpu: 2
```

`completions: 1` 表示需要一次成功完成，`parallelism: 1` 表示期望最多同时运行一个执行任务的 Pod。Pod 内部有两个训练进程。把并行度调成 2 并不会自动搭建跨两个 Pod 的进程组。这里用 `restartPolicy: Never` 和 `backoffLimit: 0` 让普通训练失败尽早暴露，方便查第一份错误日志。

```bash
kubectl create -f train-job.yaml
kubectl get job ddp-demo -o yaml
kubectl get pods -l batch.kubernetes.io/job-name=ddp-demo -o wide
```

API 接受 Job 后，Job 控制器按模板创建 Pod。调度器为 Pod 选择节点，随后节点准备容器、分配设备并启动命令。训练正常退出并满足完成条件后，控制器会把 Job 标为 `Complete`。这里讨论原生、未暂停的 Job，没有配置额外的批作业准入系统。

**Job 的 `status.startTime` 记录控制器开始处理作业的时间。** 这时候 Pod 可能都还没创建。拿到实际 Pod 名后，用下面的只读命令定位下一步。将 `ddp-demo-abcde` 换成上一条查询得到的名字，并确保各命令在同一命名空间执行。

```bash
kubectl describe pod ddp-demo-abcde
kubectl get pod ddp-demo-abcde -o yaml
kubectl logs ddp-demo-abcde -c train --timestamps
```

如果没有 Pod，先查 Job 条件、`suspend` 和 `kubectl describe job ddp-demo` 的事件。如果已经有节点，查看容器等待原因、镜像拉取和卷挂载事件。若容器已经启动，继续在日志中区分进程组初始化、模型加载和第一次取数。

## Slurm 先分配资源，再启动作业步骤

下面是另一套环境中的 `train.sbatch`。假设默认分区接受双卡作业，已配置名为 `gpu` 的通用资源（GRES），计算节点可以访问提交目录和训练环境。从仓库根目录运行 `sbatch train.sbatch`。

```bash
#!/bin/bash
#SBATCH --job-name=ddp-demo
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --time=00:30:00
#SBATCH --output=ddp-%j.out

exec srun --ntasks=1 --gres=gpu:2 \
  torchrun --standalone --nproc-per-node=2 examples/ddp_train.py --cuda
```

`sbatch` 把脚本交给控制器。默认情况下，成功提交后就会返回作业 ID。作业可能还在 `PENDING`，等待依赖满足、配额可用或合适的节点空出来。

得到资源分配（allocation）后，Slurm 在分配的节点上启动批脚本。脚本内的 `srun` 使用这份分配中的资源启动一个作业步骤（job step）。脚本和步骤都写了两张 GPU，步骤使用作业已分到的两张卡。一个 Slurm 任务运行一个 `torchrun`，再由它派生两个训练进程。若在已有分配之外单独运行 `srun`，它还可以自行申请资源。

用返回的作业 ID 替换下面的 12345。`squeue` 适合看当前状态，`sacct` 需要站点保留相应的记账记录。

```bash
squeue -j 12345 -o "%.18i %.10T %.10M %R"
scontrol show job 12345
sacct -j 12345 --format=JobID,State,Submit,Eligible,Start,End,ExitCode
```

|记账记录示例|这行能回答什么|
|---|---|
|`12345`|整个作业何时提交、何时具备运行资格、何时开始和结束|
|`12345.batch`|批脚本是否正常执行并退出|
|`12345.0`|本例第一个 `srun` 步骤何时启动、是否失败|

一个 Slurm 步骤里可以执行很多次模型前向、反向和优化器更新。`sacct` 中的步骤数无法告诉你模型更新了多少次。批作业的退出状态来自批脚本，脚本若在训练失败后又成功执行了别的命令，可能掩盖步骤失败。这里用 `exec` 让最后的 `srun` 直接返回退出状态，排查时仍要同时检查作业和步骤行。

## 实验 · 把提交到结束的时间拆成六段

以下是**两条合成时间线**，单位为秒，起点都是作业被受理的时刻。它们用于练习读数，没有在真实集群上提交上述作业。假设单次尝试、没有重新排队或暂停，各时钟已经对齐。

|事件|Kubernetes|Slurm|
|---|---|---|
|受理|0，Job 创建时间|0，`Submit`|
|观察等待的起点|5，Pod 创建时间|120，`Eligible`|
|获得放置结果|35，`PodScheduled=True` 的转换时间|300，作业 `Start`|
|启动执行单元|300，训练容器 `startedAt`|305，`12345.0` 的 `Start`|
|第一批到手|330，训练日志|330，训练日志|
|执行单元退出|930，训练容器 `finishedAt`|930，`12345.0` 的 `End`|
|作业完成|936，Job 的 `completionTime`|936，作业 `End`|

Pod 的创建时间和 Slurm 的 `Eligible` 含义不同。前者到调度成功的区间可能包含调度门控与重试，后者表示作业开始具备运行资格。两者都只能用来估算各自的等待区间。容器和作业步骤的起止边界也不同，不能拿这张表比较两个平台的调度性能。

练习使用 Python 3.10 或更高版本。`pairwise` 每次取相邻的两个事件相减，保留每个中间区间，避免把启动时间重复算进排队时间。

```python
from itertools import pairwise

events = {
    "Job":   [0,   5,  35, 300, 330, 930, 936],
    "Slurm": [0, 120, 300, 305, 330, 930, 936],
}

for name, times in events.items():
    assert len(times) == 7 and times == sorted(times)
    spans = [end - start for start, end in pairwise(times)]
    before, wait, launch, init, work, finish = spans
    first_batch = before + wait + launch + init
    print(name, spans, "first_batch", first_batch, "total", sum(spans))
    assert first_batch == times[4] - times[0]
    assert sum(spans) == times[-1] - times[0]
    assert work == 600 and finish == 6
```

```text
Job [5, 30, 265, 30, 600, 6] first_batch 330 total 936
Slurm [120, 180, 5, 25, 600, 6] first_batch 330 total 936
```

第一个作业从选好节点到容器启动用了 265 秒，先对照镜像和存储事件。仅凭这段时长，还无法判定是镜像下载慢。第二个作业有 120 秒尚未具备运行资格，随后等了 180 秒才分到资源。要向前查依赖和最早启动时间，再查等待期间的调度原因。即使把这 180 秒全部消除，第一批也还要等 150 秒。

实际测量时，给每次尝试记录 Job 和 Pod 的 UID，或 Slurm 作业和步骤 ID。第 35 课的脚本只打印部分轮次的结果，还要在第一次取到数据时另记带时间戳的日志。多进程训练可以记录各 rank 的首批时间，取最晚值表示所有 rank 都已拿到数据。若日志缺失或跨机器的时间戳倒置，先核实时钟和事件归属。

如果等待期间发现排在后面的小作业反而先启动了，怎样判断它有没有拖慢你的作业？[第 102 课](./slurm-backfill.md)用一张八卡时间表来推算。

## 自测

**基础题** Job 已经有 `status.startTime`，Pod 也分到了节点，但容器状态为 `Waiting`。此时能否断定训练进程卡在 NCCL 初始化？

::: details 查看推导
证据不足。控制器已经处理 Job，调度器也已选好节点，训练容器可能尚未启动。先查容器等待原因、事件和启动时间。只有确认进程已运行，再结合训练日志判断是否进入通信初始化。
:::

**进阶题** 在脚本中把 `srun --ntasks=1` 改成 `--ntasks=2`，每个任务仍运行 `torchrun --nproc-per-node=2`。这会按计划启动两个训练进程吗？

::: details 查看解法
原分配可能无法满足两个任务的要求，步骤会等待或失败。即使资源允许启动两个任务，每个任务都会各自启动一个独立的 `torchrun`，共尝试派生四个训练进程，还可能争用 GPU。应明确由哪一层负责派生进程，并核对任务数、可见设备和进程组成员。
:::

## 代码与延伸阅读

- [第 101 课 Python 练习](https://github.com/adamw199112/AI_infra/blob/main/examples/lessons/101_job_lifecycle.py)
- [Kubernetes · Job 的完成条件、并行度与失败处理](https://kubernetes.io/docs/concepts/workloads/controllers/job/)
- [Kubernetes Job API · startTime 与 completionTime 字段](https://kubernetes.io/docs/reference/kubernetes-api/workload-resources/job-v1/)
- [Kubernetes · Pod 条件与容器生命周期](https://kubernetes.io/docs/concepts/workloads/pods/pod-lifecycle/)
- [Slurm · 作业分配与步骤](https://slurm.schedmd.com/quickstart.html)、[sbatch](https://slurm.schedmd.com/sbatch.html) 和 [srun](https://slurm.schedmd.com/srun.html)
- [Slurm · sacct 记账字段](https://slurm.schedmd.com/sacct.html) 和 [退出码的含义](https://slurm.schedmd.com/job_exit_code.html)
