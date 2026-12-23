---
view: article
order: 53
title: 集群还空着两张 GPU，为什么 Pod 一直 Pending？
description: 从设备插件上报的卡数算到每个节点的剩余容量，用调度事件区分 GPU 碎片、设备分配失败和镜像拉取问题。
section: kubernetes
level: 基础
minutes: 13
---

> 先读 [第 51 课 · 八张 GPU 怎么分给推理服务？](./serving-parallel.md) 和 [第 15 课 · 从零搭建 vLLM 推理服务](./vllm-serve.md)

节点 A 和 B 各有 4 张同型号 GPU。服务已经有两个可接流量的副本，每个节点一个。一个副本对应一个 Pod，里面的推理容器用两张卡做张量并行（TP=2）。现在要增加第三个副本，监控显示集群还空着两张卡。还需要知道什么？

## 先看每台机器各剩多少

Kubernetes 把一个 Pod 整体调度到一个节点。即使框架支持跨机并行，这个请求两张卡的 Pod 也不能从 A 和 B 各借一张。本课假设 GPU 独占、没有切分或分时共享，CPU 和内存够用，两个节点都符合放置条件。先忽略抢占和节点扩容。

|场景|A 上其他任务占卡|B 上其他任务占卡|扣除两个服务副本后各剩多少|还能放几个双卡 Pod|
|---|---:|---:|---|---:|
|只有本服务|0|0|2、2|2|
|其他任务分散|1|1|1、1|0|
|其他任务集中|0|2|2、0|1|

第二、三行都还剩两张卡，只有第三行能把新增副本放在 A。两张分散的单卡依旧可以接收单卡任务。所谓资源碎片，要结合准备放入的任务大小来判断。

## 从设备发现到容器拿到卡

```mermaid
graph LR
    A[插件报告设备] --> B[节点公布资源] --> C[调度器选节点] --> D[节点分配设备] --> E[容器启动]
```

以 NVIDIA 的 Device Plugin 路径为例，管理员先准备好驱动、容器运行时和设备插件。节点上的插件向 kubelet 注册扩展资源名 `nvidia.com/gpu`，持续报告设备列表和健康状态。kubelet 将资源信息写入节点状态，调度器就能按这个名字和数量筛选节点。

**Capacity** 表示节点报告的资源总量，**Allocatable** 表示可供 Pod 分配的资源上限。某张设备被插件标为不健康时，后者可能减少。即使所有健康卡都已分配，Allocatable 仍可能是 4。想知道还剩多少，需要再扣除已占用的资源请求。某个模型此刻没有任何推理流量，它申请的两张卡仍归这个 Pod 使用。

调度器选定节点后，节点上的 kubelet 管理具体设备 ID，并调用插件的 `Allocate` 接口获取容器所需的设备配置。容器运行时据此暴露设备。调度成功只说明找到了节点，模型能否装入显存、两张卡之间的互连是否合适，还需另外验证。

## 在容器上声明两张卡

以下是 Deployment 的 `spec.template.spec.containers` 中的一项。镜像地址是占位符，假定镜像已经配置好模型路径和推理入口。把片段放进实际模板前，还需要替换镜像并核对参数。

```yaml
- name: inference
  image: registry.example.com/inference:v1
  args: ["--tensor-parallel-size", "2"]
  resources:
    limits:
      nvidia.com/gpu: 2
```

这里有两个独立设置。`limits` 中的整数 2 申请了设备，启动参数让推理引擎在两张卡上切分模型。只改后者，调度器不会替你多找一张卡。只改前者，单卡程序也不会自己开始张量并行。

GPU 只写 `limits` 时，Kubernetes 会默认使用相同的 `requests`。显式填写两者时，GPU 数量必须相同。不能只为 GPU 填写 `requests` 而省略 `limits`。一张整卡的资源请求也没有描述显存大小。混用不同卡型时，还要在核实节点标签后配置节点选择条件或亲和性。

## 实验 · 先整除，再求和

设每个节点剩余 $F_i$ 张卡，一个副本需要 $g$ 张。仅考虑这一个资源约束，最多还能增加的副本数是

$$
N_{\rm add}=\sum_i\left\lfloor\frac{F_i}{g}\right\rfloor
$$

如果先把空闲卡数求和再整除，就暗含了允许跨节点拼卡的假设。下面的程序把两种结果一起打印出来，并列出至少能接收一个新 Pod 的节点。

```python
allocatable = {"A": 4, "B": 4}
ready = {"A": 1, "B": 1}
gpus = 2

def plan(other):
    free = {n: count - ready[n] * gpus - other[n]
            for n, count in allocatable.items()}
    assert min(free.values()) >= 0
    eligible = [n for n, count in free.items() if count >= gpus]
    slots = sum(count // gpus for count in free.values())
    pooled = sum(free.values()) // gpus
    print(free, "pooled", pooled, "slots", slots, "nodes", eligible)
    return slots, eligible

assert plan({"A": 0, "B": 0}) == (2, ["A", "B"])
assert plan({"A": 1, "B": 1}) == (0, [])
assert plan({"A": 0, "B": 2}) == (1, ["A"])
```

分散时 `pooled` 为 1，`slots` 为 0，候选节点列表为空。程序里的 `ready` 只用于描述初始状态，假设服务的两个 Pod 都已经就绪。实际盘点时，还要计入已经占卡但尚未就绪的 Pod，以及正在退出但尚未释放资源的 Pod。

[打开放置实验，比较剩余 1、1 和 2、0 的情况 →](../labs/placement.md)

## 排查 Pending，先问分配到节点了吗

在有读取权限的集群上，用实际命名空间、Pod 和节点名替换示例值。先检查 Pod 的 `Node`、`Conditions` 和最近的 `Events`，再看节点的 `Allocatable` 和 `Allocated resources`。

```bash
kubectl describe pod inference-abc -n serving
kubectl describe node gpu-a
kubectl describe node gpu-b
```

|观察到的证据|下一步|
|---|---|
|没有节点，事件含 `FailedScheduling` 和 `Insufficient nvidia.com/gpu`|核对每个候选节点上报的 GPU 名称、可分配量和已请求量。若资源名缺失，再查驱动、插件注册和设备健康|
|没有节点，事件提到标签、亲和性或污点|逐项核对节点选择规则和容忍度。可能只有不符合条件的节点有空卡|
|已有节点，事件指向设备分配失败|检查该节点的设备插件与 kubelet 日志，核实设备健康及运行时配置|
|已有节点，容器等待原因是 `ImagePullBackOff`|检查镜像地址、仓库访问权限和拉取事件。增加 GPU 无法解决拉取失败|

Pending 覆盖等待调度和部分容器启动准备时间。已经分配了节点的 Pod 也可能显示 Pending。再往后，进程已经运行但模型还在预热时，Pod 可能显示 Running，仍未 Ready。下一课用这段时间解释滚动发布为什么需要预留容量。

## 自测

**基础题** 两台节点分别空出 3 张和 1 张 GPU，还能放几个同样的双卡副本？

::: details 查看推导
A 可以放 1 个，B 可以放 0 个，共 1 个。放好后两边各剩 1 张，即使集群合计还有 2 张，也放不下下一个双卡副本。
:::

**进阶题** A 报告 Capacity 为 4、Allocatable 为 3，已有一个双卡 Pod。B 还有一张空卡。可以把新副本放在 A 吗？

::: details 查看解法
A 只剩 3 减 2 等于 1 张可分配卡，B 也只有 1 张。当前不能放置。先检查设备健康和插件上报，确认为什么可分配量减少。直接把 Capacity 当成可分配量会多算一张卡。
:::

## 代码与延伸阅读

- [本课的 Python 练习](https://github.com/adamw199112/AI_infra/blob/main/examples/lessons/53_gpu_scheduling.py) · 只需 Python 3.10 或更高版本
- [Kubernetes 的 GPU 资源声明与调度规则](https://kubernetes.io/docs/tasks/manage-gpus/scheduling-gpus/)
- [设备插件注册、健康检查与 Allocate 接口](https://kubernetes.io/docs/concepts/extend-kubernetes/compute-storage-net/device-plugins/)
- [容器与 Pod 的资源请求和限制](https://kubernetes.io/docs/concepts/configuration/manage-resources-containers/)
