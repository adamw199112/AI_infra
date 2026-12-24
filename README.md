# AI Infra Lab

中文 AI 基础设施学习站。先沿着一次大模型请求理解分词、GPU 计算、显存读写与推理缓存，再学习多卡训练、集群调度、后训练和模型发布前的评测。入门练习只需要 Python 3，交互实验在浏览器本地运行。

- 从[第一课](docs/articles/overview.md)开始，或在网站的「学习路线」中阅读第一期的六个基础主题。目前共有 124 课、52 个交互实验。
- [第十二期 · 模型评测](https://adamw199112.github.io/AI_infra/articles/eval-manifest.html)从核对题号讲到模型发布前的回归检查。配套 8 个练习、4 个交互实验和一份可逐题复算的验收报告。
- [第十一期 · 后训练](https://adamw199112.github.io/AI_infra/articles/sft-labels.html)从监督标签讲到 GRPO 采样与权重同步。配套 8 个练习、4 个交互实验和一份八卡后训练回放案例。
- [第十期 · 集群调度](https://adamw199112.github.io/AI_infra/articles/job-lifecycle.html)从作业提交讲到多租户资源分配。配套 8 个练习、4 个交互实验和一份可复算的双队列调度案例。
- [第九期 · 数据管线](https://adamw199112.github.io/AI_infra/articles/data-shards.html)从分片与采样讲到训练吞吐验证。配套 8 个练习、4 个交互实验和 432 批 DataLoader 本机计时记录。
- [第八期 · 集群网络](https://adamw199112.github.io/AI_infra/articles/ib-roce.html)从交换机排队讲到多机通信排查。用浏览器回放 135 轮双进程 CPU 实测，分辨进程晚到和通信耗时。
- [第七期 · AI 编译器](https://adamw199112.github.io/AI_infra/articles/dynamo-graph.html)从计算图捕获讲到编译收益验证，配有 8 个标准库练习、4 个交互实验、4 个 PyTorch CPU 程序和 1 个 MLIR 示例。
- [第六期 · 分布式训练](https://adamw199112.github.io/AI_infra/articles/megatron-mesh.html)从 16 个进程如何分组讲到训练中断后如何恢复。配有 8 个标准库练习、4 个交互实验和 3 个 PyTorch CPU 程序。
- 在「文章库」按主题筛选，使用 Ctrl K 或 ⌘ K 搜索文章和实验。阅读进度保存在当前浏览器。
- 在「实验室」估算单卡推理显存和 KV Cache，探索 Roofline 性能上限和 GPU 架构。容量与性能结果基于简化模型，部署前需实际压测。

## 第二期 · 从模型部署到性能优化

从[第 13 课](https://adamw199112.github.io/AI_infra/articles/benchmark-report.html)开始，也可以按下表选读。每课提供前置知识、图解、可独立执行的 Python 练习、分级自测和原始参考资料。

|课号|专题|动手任务|
|---|---|---|
|13–16|[部署与压测](docs/articles/benchmark-report.md)|核算模型存储，启动 vLLM，对照延迟目标选并发|
|17–20|[CUDA 与性能分析](docs/articles/cuda-vector-add.md)|编译向量加法，模拟 Warp 调度和访存，读 Nsight 报告|
|21–24|[Triton 算子](docs/articles/triton-intro.md)|用掩码处理尾块，写归约、融合和分块矩阵乘|
|25–28|[Attention 优化](docs/articles/attention.md)|从显式注意力推导在线归一化，核对 Triton 输出|
|29–32|[vLLM 引擎](docs/articles/vllm-request.md)|沿 v0.11.2 的 V1 路径跟踪调度与缓存页|
|33–36|[多卡训练与通信](docs/articles/ring-allreduce.md)|手算环形归约，训练两个 DDP 副本，估算 ZeRO 显存|

[代码目录](examples/README.md)区分标准库练习、CPU 验证与 GPU 测量。[实验室](https://adamw199112.github.io/AI_infra/labs/)新增六个可暂停、调参、单步和重置的模拟器。模拟器展示原理，不提供硬件性能预测。

## 第三期 · 推理优化

第 37–44 课用同一个小模型回答两个问题。权重量化如何影响质量？提议更多候选何时能节省解码时间？

|课号|专题|配套实验|
|---|---|---|
|37–39|[权重打包、离群值和校准](docs/articles/weight-packing.md)|[量化误差实验室](https://adamw199112.github.io/AI_infra/labs/quantization.html)|
|40–42|[贪心验证、拒绝采样与收益预测](docs/articles/speculative-decoding.md)|[推测采样校验器](https://adamw199112.github.io/AI_infra/labs/sampling.html)与[草稿长度与延迟](https://adamw199112.github.io/AI_infra/labs/draft-cost.html)|
|43–44|[在 CPU 上复查质量和延迟](docs/articles/quantization-benchmark.md)|[训练与测量脚本](examples/inference/run.py)及[原始记录](examples/inference/results.json)|
|45–47|[MoE 路由、专家容量与专家并行](docs/articles/moe-routing.md)|[追踪 Token 的路由和往返载荷](https://adamw199112.github.io/AI_infra/labs/routing.html)|
|48–50|[长上下文、滑动窗口与上下文并行](docs/articles/long-context.md)|[比较可见位置、配对数与 KV 缓存](https://adamw199112.github.io/AI_infra/labs/window.html)|
|51–52|[多卡布局与预填充、解码分离](docs/articles/serving-parallel.md)|[估算 KV 迁移成本和排队时间](https://adamw199112.github.io/AI_infra/labs/handoff.html)|

在[代码目录](examples/README.md)查看运行命令。质量实验读取打包后还原的浮点权重。速度实验使用合成序列、规则草稿和无 KV Cache 的 CPU 解码，结果仅适用于该实验设置。

第 45–52 课的容量和延迟来自教学算例。[双进程实验](examples/scaling/handoff.py)使用本机 TCP 回环，核对前缀复用前后的 KV 字节数和数据顺序。运行时只需 Python 3.10 或更高版本，不依赖 GPU。

## 第四期 · 生产实践

两台四卡机器能否在发布新版本的同时接住流量高峰？第 53–60 课从节点上的空闲卡数出发，逐步核对服务质量、启动时间和费用。

|课号|专题|配套实验|
|---|---|---|
|53–54|[GPU 调度](docs/articles/gpu-scheduling.md)与[滚动发布](docs/articles/inference-rollout.md)|[GPU 调度实验室](https://adamw199112.github.io/AI_infra/labs/placement.html)|
|55–56|[推理服务监控](docs/articles/inference-metrics.md)与[延迟目标](docs/articles/latency-slo.md)|[首字延迟与错误预算](https://adamw199112.github.io/AI_infra/labs/slo.html)|
|57–58|[队列驱动的弹性扩缩容](docs/articles/autoscaling.md)与[冷启动](docs/articles/cold-start.md)|[冷启动与扩容回放](https://adamw199112.github.io/AI_infra/labs/elasticity.html)|
|59–60|[单位成本](docs/articles/inference-cost.md)与[容量策略对照](docs/articles/capacity-replay.md)|[推理成本对照台](https://adamw199112.github.io/AI_infra/labs/unit-cost.html)|

用 Python 3.10+ 在仓库根目录运行 `python3 examples/production/replay.py`，再加上 `--delay 60`，比较高峰晚到一分钟时哪些策略还能按时交付。回放使用合成请求和假设单价，无需 GPU 或 Kubernetes 集群。详见[复现与 CSV 导出说明](examples/README.md#第四期回放与导出)。

## 第五期 · 性能工程

一个内核加速后，整步训练能省下多少时间？第 61–68 课先验证内核结果，再追踪内存访问和任务依赖，最后比较不同梯度分桶方案留下的通信等待。

|课号|专题|配套实验|
|---|---|---|
|61–62|CUDA 内核实战 · [两级归约](docs/articles/block-reduce.md)与[分块转置](docs/articles/tiled-transpose.md)|[转置访存实验](https://adamw199112.github.io/AI_infra/labs/transpose.html)|
|63–64|Triton 调优 · [GEMM 分组调度](docs/articles/grouped-gemm.md)与[配置筛选](docs/articles/kernel-tuning.md)|[GEMM 分组实验](https://adamw199112.github.io/AI_infra/labs/grouped.html)|
|65–66|Nsight 性能分析 · [时间线](docs/articles/nsight-timeline.md)与[访存计数器](docs/articles/nsight-counters.md)|[内核与关键路径](https://adamw199112.github.io/AI_infra/labs/critical-path.html)|
|67–68|通信与计算重叠 · [梯度分桶](docs/articles/gradient-buckets.md)与[逐桶回放](docs/articles/overlap-replay.md)|[梯度通信时间线](https://adamw199112.github.io/AI_infra/labs/overlap.html)|

没有 GPU 也可以用 Python 3.10+ 运行 `python3 examples/performance/overlap.py`，核对反向传播结束后还要等待多久。CUDA 示例通过了 nvcc 编译，Triton GEMM 通过了 CPU 解释器检查与 SM80 离线编译。第五期没有 GPU 真机性能数据，示例耗时来自教学设定。详见[运行与验证方法](examples/README.md#第五期性能工程)。

## 第六期 · 分布式训练

第 69–76 课沿着一次训练任务展开。先给进程分组、安排微批次，再核对分片参数、训练精度和更新次数。最后让训练中断，检查恢复后的结果是否与连续训练一致。

|课号|专题|配套实验|
|---|---|---|
|69–70|[Megatron-Core 通信组](docs/articles/megatron-mesh.md)与[流水线微批次](docs/articles/pipeline-batches.md)|[三维并行分组实验](https://adamw199112.github.io/AI_infra/labs/mesh.html)|
|71–72|[FSDP2 参数生命周期](docs/articles/fsdp-lifecycle.md)与[显存峰值](docs/articles/fsdp-peak.md)|[FSDP 显存实验](https://adamw199112.github.io/AI_infra/labs/shards.html)|
|73–74|[FP16 与 BF16](docs/articles/mixed-precision.md)及[梯度累积与损失缩放](docs/articles/loss-scaling.md)|[损失缩放回放](https://adamw199112.github.io/AI_infra/labs/scaler.html)|
|75–76|[检查点状态](docs/articles/checkpoint-state.md)与[恢复一致性验证](docs/articles/restart-verification.md)|[断点恢复实验](https://adamw199112.github.io/AI_infra/labs/recovery.html)|

只用 Python 标准库即可运行 `python3 examples/training/restart.py --csv`，查看第 10 步后中断时需要重放的样本。安装 PyTorch CPU 版后可实际运行[分片训练](examples/training/fsdp_cpu.py)、[混合精度更新](examples/training/amp_step.py)和[双进程重启](examples/training/restart.py)。这些实验验证状态和数值，不提供 GPU 性能或显存实测。详见[第六期运行方法](examples/README.md#第六期分布式训练)。

## 第七期 · AI 编译器

第 77–84 课从 `torch.compile` 第一次调用开始。读完后，你可以用一张 FX 图说明捕获边界，读出一个融合循环的输入输出，检查改写后的值和梯度，再决定是否值得付首次编译的开销。

|课号|文章|配套实验|
|---|---|---|
|77–78|[TorchDynamo 捕获](docs/articles/dynamo-graph.md)与[形状守卫](docs/articles/shape-guards.md)|[编译缓存回放](https://adamw199112.github.io/AI_infra/labs/guards.html)|
|79–80|[前后向图](docs/articles/aot-autograd.md)与[Inductor 融合](docs/articles/inductor-fusion.md)|[算子融合与访存](https://adamw199112.github.io/AI_infra/labs/fusion.html)|
|81–82|[读懂 MLIR](docs/articles/mlir-ssa.md)与[优化管线](docs/articles/mlir-passes.md)|[MLIR 优化顺序实验](https://adamw199112.github.io/AI_infra/labs/passes.html)|
|83–84|[输出与梯度校验](docs/articles/compiler-accuracy.md)与[编译成本](docs/articles/compile-cost.md)|[编译成本计算器](https://adamw199112.github.io/AI_infra/labs/compile-cost.html)|

[实验说明](examples/README.md#第七期编译器实验)区分了标准库练习、PyTorch CPU 实验和 LLVM 工具。第 84 课的[计时摘要](examples/compiler/cpu-run.txt)与[逐轮记录](examples/compiler/cpu-rounds.csv)来自一次单线程 CPU 测量，可用计算器复算累计成本。

## 第八期 · 集群网络与通信优化

一次 AllReduce 多花了 5 毫秒，应该先查交换机，还是先查各进程什么时候进入通信？第 85–92 课沿着发送端、网卡、交换机和接收端逐步定位问题。四个实验均可在浏览器里运行。

|课号|课程|交互实验|
|---|---|---|
|85–86|[InfiniBand 与 RoCEv2](docs/articles/ib-roce.md)、[多路突发与拥塞反馈](docs/articles/incast-queue.md)|[突发流量与排队](https://adamw199112.github.io/AI_infra/labs/incast.html)|
|87–88|[RDMA 队列与缓冲区](docs/articles/rdma-queues.md)、[GPUDirect RDMA](docs/articles/gpudirect.md)|[显存直传与分块流水线](https://adamw199112.github.io/AI_infra/labs/gdr.html)|
|89–90|[NCCL 拓扑](docs/articles/nccl-topology.md)、[nccl-tests 报告解读](docs/articles/nccl-tests.md)|[跨机归约环实验](https://adamw199112.github.io/AI_infra/labs/rails.html)|
|91–92|[Gloo 双进程计时](docs/articles/gloo-timing.md)、[通信变慢排查](docs/articles/arrival-analysis.md)|[双进程通信时间线](https://adamw199112.github.io/AI_infra/labs/arrival.html)|

[实验说明](examples/README.md#第八期集群网络实验)包含八个标准库练习、分块传输模拟、NCCL 合成报告解析和 Gloo 采样方法。最后一个实验读取[本机双进程 CPU 记录](docs/.vitepress/theme/gloo-trace.json)，可与 [Python 分析程序](examples/network/arrival.py)逐轮核对。实际多机带宽需要在目标集群测量。

## 第九期 · 训练数据管线与存储优化

八台机器的带宽只用了标称值的一半，训练为什么还在等数据？第 93–100 课从样本的去向查起，沿着 DataLoader、预取队列和存储请求，一直追到主进程真正等了多久。

|课号|课程|交互实验|
|---|---|---|
|93–94|[分片与样本覆盖](docs/articles/data-shards.md)、[分布式采样](docs/articles/distributed-sampler.md)|[分布式采样与补齐](https://adamw199112.github.io/AI_infra/labs/sampler.html)|
|95–96|[DataLoader 进程](docs/articles/loader-workers.md)、[异步预取](docs/articles/async-prefetch.md)|[预取队列时间线](https://adamw199112.github.io/AI_infra/labs/prefetch.html)|
|97–98|[小文件与打包](docs/articles/storage-layout.md)、[共享存储](docs/articles/shared-storage.md)|[共享存储容量规划](https://adamw199112.github.io/AI_infra/labs/storage.html)|
|99–100|[逐批计时](docs/articles/loader-timing.md)、[有效吞吐](docs/articles/input-throughput.md)|[DataLoader 吞吐回放](https://adamw199112.github.io/AI_infra/labs/loader-trace.html)|

[实验说明](examples/README.md#第九期数据管线实验)包含 8 个标准库练习、一个本地文件打包实验和 PyTorch 采集方法。网页与 [Python 分析程序](examples/data/analyze.py)共用同一份 [432 批 CPU 记录](docs/.vitepress/theme/loader-trace.json)，无需 GPU 即可逐批复算等待占比和吞吐。

## 第十期 · AI 集群调度与资源管理

训练作业提交了，为什么还没跑第一批数据？第 101–108 课从作业状态查起，依次检查队列、设备位置、成员是否到齐和团队配额。在最后的八卡调度实验中，两种策略都在 21 分钟跑完，只有一种能让两个团队的每一份作业都按时拿到卡。

|课号|课程|交互实验|
|---|---|---|
|101–102|[Kubernetes 与 Slurm 作业状态](docs/articles/job-lifecycle.md)、[预约与回填](docs/articles/slurm-backfill.md)|[Slurm 回填时间线](https://adamw199112.github.io/AI_infra/labs/backfill.html)|
|103–104|[GPU 共享与隔离](docs/articles/gpu-sharing.md)、[拓扑感知选卡](docs/articles/topology-placement.md)|[GPU 与网卡亲和性](https://adamw199112.github.io/AI_infra/labs/locality.html)|
|105–106|[成组调度](docs/articles/gang-admission.md)、[队列准入与就绪](docs/articles/queue-admission.md)|[成组调度实验](https://adamw199112.github.io/AI_infra/labs/gang.html)|
|107–108|[多租户配额与借用](docs/articles/tenant-quota.md)、[作业回放实战](docs/articles/scheduler-replay.md)|[多租户队列回放](https://adamw199112.github.io/AI_infra/labs/tenants.html)|

[实验说明](examples/README.md#第十期集群调度实验)提供 8 个标准库练习和三种策略的复算方法。网页与 [Python 回放程序](examples/scheduling/replay.py)读取同一份[模拟作业清单](docs/.vitepress/theme/jobs.json)，可导出 CSV 逐项核对，无需连接集群。

## 第十一期 · 大模型后训练基础设施

为什么 72 条回答只用了 60 条？第 109–116 课从一个词该不该计入损失讲起，逐项核算低秩微调、偏好学习和在线采样的开销。最后把八张卡分给生成端和训练端，检查缩短总耗时的代价。

|课号|课程|交互实验|
|---|---|---|
|109–110|[SFT 的监督标签](docs/articles/sft-labels.md)、[对话打包与隔离](docs/articles/sequence-packing.md)|[监督标签检查器](https://adamw199112.github.io/AI_infra/labs/labels.html)|
|111–112|[LoRA 的低秩更新](docs/articles/lora-budget.md)、[QLoRA 的显存开销](docs/articles/qlora-memory.md)|[微调显存预算](https://adamw199112.github.io/AI_infra/labs/adapters.html)|
|113–114|[DPO 偏好对](docs/articles/dpo-pairs.md)、[RLHF 在线反馈](docs/articles/rlhf-loop.md)|[偏好数据追踪](https://adamw199112.github.io/AI_infra/labs/preference.html)|
|115–116|[GRPO 成组采样](docs/articles/grpo-groups.md)、[八卡后训练回放](docs/articles/post-training-replay.md)|[后训练流水线回放](https://adamw199112.github.io/AI_infra/labs/rollout.html)|

[实验说明](examples/README.md#第十一期后训练实验)包含 8 个标准库练习和多种分卡方案的复算步骤。网页与 [Python 程序](examples/post_training/replay.py)读取同一份[模拟记录](docs/.vitepress/theme/rollouts.json)，可导出每一批的处理时刻、策略版本和丢弃原因。

## 第十二期 · 大模型评测与回归验证

候选模型的加权正确率从 71% 提高到 77%，为什么仍然没通过验收？第 117–124 课从两份各有五行的评测结果开始，逐步核对样本、输出格式和计分方式，再用分组质量、尾延迟和费用判断是否达到发布要求。

|课号|课程|交互实验|
|---|---|---|
|117–118|[评测清单与题号](docs/articles/eval-manifest.md)、[配置复现与缓存复用](docs/articles/eval-reproducibility.md)|[评测清单对照](https://adamw199112.github.io/AI_infra/labs/manifest.html)|
|119–120|[答案解析与计分](docs/articles/answer-scoring.md)、[pass@k 与多数投票](docs/articles/pass-at-k.md)|[多次采样计分](https://adamw199112.github.io/AI_infra/labs/pass-k.html)|
|121–122|[换序盲评](docs/articles/judge-order.md)、[配对重采样](docs/articles/paired-bootstrap.md)|[配对评测与裁判偏差](https://adamw199112.github.io/AI_infra/labs/paired.html)|
|123–124|[分组质量与流量权重](docs/articles/eval-slices.md)、[发布验收](docs/articles/release-check.md)|[发布前的回归检查](https://adamw199112.github.io/AI_infra/labs/regression.html)|

在仓库根目录运行 `python3 -I examples/evaluation/regression.py`，用网页和 [Python 程序](examples/evaluation/regression.py)分别检查这 [60 条合成记录](docs/.vitepress/theme/evaluation.json)。[实验说明](examples/README.md#第十二期模型评测实验)包含 8 个标准库练习、CSV 复算步骤和自定义输入格式。无需模型服务或 GPU。

## 本地运行

推荐使用 Node.js 24、npm 和 Python 3。

```sh
npm ci
npm run dev
```

开发服务器默认路径为 `/AI_infra/`。运行 `npm test` 检查计算公式和文章示例。运行 `npm run build` 生成静态站点 `docs/.vitepress/dist/`。预览构建产物和运行浏览器测试时，在两个终端中分别执行下列命令。

```sh
npm run preview -- --port 3000
```

```sh
npm run test:browser
```

浏览器测试使用系统 Chromium，可用环境变量 `CHROMIUM_PATH` 指定可执行文件路径，默认值为 `/usr/bin/chromium`。如需测试其他地址，设置 `TEST_URL` 为含结尾斜杠的站点根地址。

## 发布到 GitHub Pages

在仓库的 **Settings → Pages → Build and deployment** 中将 **Source** 设为 **GitHub Actions**。将源码推送到 `main` 后，工作流会运行测试、构建静态文件并部署。若先推送后开启 Pages，在 **Actions → Publish AI Infra Lab → Run workflow** 重新运行工作流。

站点按 `adamw199112/AI_infra` 配置。更换仓库时，更新 `docs/.vitepress/config.mjs` 中的默认路径和站点地图域名，以及 `docs/.vitepress/theme/catalog.js` 中的仓库地址。其他部署路径也可以通过 `SITE_BASE` 设置。

## 增加课程

在 `docs/articles/` 新建一个 Markdown 文件，使用唯一的正整数课号。文章列表、搜索、章节导航和学习进度会读取文件头信息。

```yaml
---
view: article
order: 125
title: 怎样验证训练吞吐？
description: 从迭代记录估计每秒有效样本数。
section: collective
level: 进阶
minutes: 12
---
```

主题标识与实验的注册表见 [catalog.js](docs/.vitepress/theme/catalog.js)。文章正文从二级标题开始，可使用 KaTeX 公式、Mermaid 流程图、独立运行的 Python 代码块和可展开的自测答案。示例格式见 [GPU 体系结构](docs/articles/gpu-architecture.md)。

- `docs/.vitepress/theme/components` 存放页面组件。
- `docs/.vitepress/theme/simulations.mjs` 存放六个逐步模拟器的状态更新逻辑。
- `docs/.vitepress/theme/metrics.mjs` 存放显存与 Roofline 计算公式。
- `docs/.vitepress/theme/inference.mjs` 和 `scaling.mjs` 分别实现量化与推测解码实验、专家路由与缓存实验的计算逻辑。
- `docs/.vitepress/theme/operations.mjs` 实现 GPU 调度、错误预算、扩容和成本回放，配套的 Python 程序见 [replay.py](examples/production/replay.py)。
- `docs/.vitepress/theme/performance.mjs` 实现转置访存、GEMM 分组、关键路径与通信重叠实验，逐桶回放可用 [overlap.py](examples/performance/overlap.py) 复核。
- `docs/.vitepress/theme/training.mjs` 实现并行分组、FSDP 显存、损失缩放与断点恢复实验，恢复计划可用 [restart.py](examples/training/restart.py) 导出。
- `docs/.vitepress/theme/compiler.mjs` 实现编译缓存、融合访存、MLIR 优化顺序与编译成本实验。
- `docs/.vitepress/theme/network.mjs` 实现出口排队、分块传输、跨机归约环和 Gloo 时间线的计算，配套脚本见 [network](examples/network)。
- `docs/.vitepress/theme/data-pipeline.mjs` 实现采样、预取、存储容量与 DataLoader 计时实验，配套脚本见 [data](examples/data)。
- `docs/.vitepress/theme/scheduling.mjs` 实现回填、拓扑选卡、成组调度和多租户队列实验，配套脚本见 [scheduling](examples/scheduling)。
- `docs/.vitepress/theme/post-training.mjs` 实现监督标签、微调显存、偏好数据与后训练流水线实验，配套脚本见 [post_training](examples/post_training)。
- `docs/.vitepress/theme/evaluation.mjs` 实现评测清单对照、多次采样计分、配对评测与回归检查，可用 [regression.py](examples/evaluation/regression.py) 复算发布报告。
- `scripts/processor.mjs` 和 `scripts/topics.mjs` 生成首页 SVG 插图，在项目根目录用 Node.js 运行即可更新。

## 依赖与许可

页面使用 VitePress、Vue、Lucide、KaTeX 和 Inter。文章中的外部链接指向论文、技术报告或项目文档。依赖许可见 [第三方许可](THIRD_PARTY_NOTICES.txt)。
