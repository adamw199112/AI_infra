# AI Infra Lab 代码实验

从仓库根目录运行。第 13 至 124 课在 `lessons/` 中各有一个只依赖 Python 3.10+ 标准库的小实验，使用教学输入。所有断言都可以离线执行。

```bash
python examples/lessons/13_benchmark_report.py
for file in examples/lessons/*.py; do python "$file" || break; done
```

## 第 17 至 20 课 · CUDA

需要可用的 NVIDIA GPU、驱动与对应 CUDA Toolkit。下列程序将向量相加并逐元素验证。性能剖析流程见[第 20 课](../docs/articles/nsight.md)。

```bash
nvcc -O3 -lineinfo examples/gpu/vector_add.cu -o vector_add
./vector_add
```

## 第 21 至 28 课 · Triton 与 PyTorch

在 Linux x86-64、Python 3.12、PyTorch 2.8.0+cpu、Triton 3.4.0、NumPy 1.26.4 下验证了下列解释器路径。这里固定 NumPy 的版本，以兼容该版本解释器的循环索引转换。不要与 vLLM 的二进制依赖混装。

```bash
python3.12 -m venv .venv-cpu
source .venv-cpu/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install triton==3.4.0 numpy==1.26.4
TRITON_INTERPRET=1 python examples/gpu/kernels.py all
python examples/attention.py
```

若有支持的 NVIDIA GPU，请在独立环境按 [PyTorch 官方安装说明](https://pytorch.org/get-started/previous-versions/) 安装 CUDA 版 PyTorch 2.8.0 与匹配的 Triton 3.4.0，再运行以下命令。

```bash
python examples/gpu/kernels.py all
python examples/gpu/kernels.py flash --bench
```

可选算子为 `add`、`softmax`、`rms`、`gemm`、`flash`。每项先检查最大绝对误差与逐元素容差。`--bench` 会换成更大的输入，报告 Triton 和 PyTorch 参考表达式的中位数、第 20 和第 80 百分位耗时，单位为毫秒。Triton 预分配输出，PyTorch 表达式可分配中间张量。请同时报告 GPU 型号、驱动、输入形状和数据类型。解释器或离线编译结果不能用来估算 GPU 吞吐。

示例仅覆盖连续 FP16 张量、前向计算及文中给出的形状。Flash 示例限单头、方形因果掩码、无 dropout。请独立验证业务输入、其他硬件和软件版本。

## 第 32 课 · 前缀缓存

在独立的 vLLM 0.11.2 环境中按[第 15 课](../docs/articles/vllm-serve.md)启动指定的本机模型，按[第 32 课](../docs/articles/prefix-caching.md)分别打开和关闭前缀缓存。`python examples/prefix_probe.py` 向本机 8000 端口串行发送 1 次预热、两组各 12 次合成请求，报告可见首字等待和计数器增量。不要和其他流量混测。

## 第 35 课 · 分布式训练

可复用上面的 CPU 环境。双进程脚本拟合 y = 3x + 2，检查梯度更新结果和参数副本。需要端口可用的本地环境。

```bash
OMP_NUM_THREADS=1 torchrun --standalone --nproc-per-node=2 examples/ddp_train.py
```

NVIDIA 双卡环境中使用具备 NCCL 的 PyTorch，命令末尾追加 `--cuda`。详见[第 35 课](../docs/articles/ddp.md)。

## 第 37 至 44 课 · 量化与推测解码

第 37 至 44 课均有 `lessons/` 标准库练习。第 43、44 课的完整实验使用 PyTorch CPU，依赖安装后无需下载模型或数据。下面的命令从仓库根目录执行，将本机记录保存在仓库外。请保留 [results.json](inference/results.json) 供复核。

```bash
python3.12 -m venv .venv-inference
source .venv-inference/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install numpy==1.26.4
python examples/inference/run.py > ../my-run.json
```

- `config` 记录模型规模、线程数、训练轮数与软件版本。原始测量使用 Linux x86-64、Intel Xeon Platinum 8573C 和一个 PyTorch 计算线程。默认训练 300 步，6 组生成配置各计时 12 轮。
- `weights` 给出表示所需的数据字节数、测试负对数似然、困惑度、正确率和预测一致率。线性层量化，解包后以 FP32 做前向。其余参数保持 FP32。
- `decode` 保留每轮毫秒耗时、目标模型调用次数、被接受的草稿数和总提议数。每轮连续生成 8 段各 32 枚新 Token。每条结果均与同一目标模型的贪心输出核对。
- 快速检查可用 `python examples/inference/run.py --steps 5 --repeats 1`。改变训练步数会改变模型及结果。测量分布随硬件和系统负载波动，不能把参考加速比作为通过阈值。

详见[量化评估](../docs/articles/quantization-benchmark.md)和[解码对照](../docs/articles/speculative-benchmark.md)。

## 第 45 至 52 课 · MoE、长上下文与分布式推理

这八个练习只用 Python 3.10+ 标准库。可在仓库根目录依次运行以下命令。

```bash
python3 examples/lessons/45_moe_routing.py
python3 examples/lessons/46_expert_capacity.py
python3 examples/lessons/47_expert_parallel.py
python3 examples/lessons/48_long_context.py
python3 examples/lessons/49_sliding_window.py
python3 examples/lessons/50_context_parallel.py
python3 examples/lessons/51_serving_parallel.py
python3 examples/lessons/52_prefill_decode_split.py
```

第 47 课用列表跟踪分片顺序，第 50 课在一个进程中合并分片注意力。第 52 课的排队模型使用假设带宽。若想验证两个进程确实能交接数据，再运行 `python3 examples/scaling/handoff.py`。

程序只绑定本机回环地址的临时端口。它把 32 个位置各自的 K、V 编成编号，按位置、层、K 或 V、头、通道排列。每个位置有 2 层、2 个头、每头 8 维，每个编号 2 字节，合计 128 字节。接收端根据位置编号验证顺序、长度和内容，最后确认完整缓存。

|目标端已有位置|传输的 KV 载荷|核对后位置|
|---:|---:|---:|
|0|4,096 B|32|
|16|2,048 B|32|
|32|0 B|32|

表中不计帧头和确认消息。这个缩小的示例验证数据交接，不衡量 GPU 互连速度。修改 `POSITIONS//2` 为 `POSITIONS-1`，预测第二次还要发送多少字节，再运行检查。

## 第 53 至 60 课 · 生产实践

这八个练习可在本机离线执行。先从两台四卡机器上分配双卡 Pod，再检查滚动更新、延迟分布和扩容决策。文章中的 Kubernetes 和 PromQL 示例另需相应环境。

```bash
python3 examples/lessons/53_gpu_scheduling.py
python3 examples/lessons/54_inference_rollout.py
python3 examples/lessons/55_inference_metrics.py
python3 examples/lessons/56_latency_slo.py
python3 examples/lessons/57_autoscaling.py
python3 examples/lessons/58_cold_start.py
python3 examples/lessons/59_inference_cost.py
python3 examples/lessons/60_capacity_replay.py
```

### 第四期回放与导出

[第 60 课](../docs/articles/capacity-replay.md)的[完整回放程序](production/replay.py)使用先进先出队列逐条追踪请求。先比较四种策略，再把实际高峰推迟一分钟，保留原定的预热计划。

```bash
python3 examples/production/replay.py
python3 examples/production/replay.py --delay 60 --price 3 --target 95
python3 examples/production/replay.py --delay 60 --csv > python-60.csv
```

- 五分钟分为 10 个 30 秒的时间桶。普通桶到达 90 条请求，连续三个高峰桶各到达 210 条，总计 1,260 条。`--delay` 可选 0、30、60 秒。
- 每个副本占两张 GPU，启动用两桶，就绪后每桶最多完成 60 条。启动和空闲都收费。`--price` 是每张卡每小时的假设单价，默认 3 元，可取 1 到 20 的整数。
- `--target` 是要求在到达桶内完成的最低百分比，默认 95，可取 50 到 100 的整数。回放只在按时率达标且期末队列清空的策略中选费用最低者。这个指标与[第 56 课的首字达标率](../docs/articles/latency-slo.md)分开计算。

策略 2、3 分别从两个、三个副本起步，有积压时逐次扩到最多四个。策略 4 常驻四个副本。策略 0 常驻两个，额外两个只在第 1–5 桶计费，第 3–5 桶接单。按默认参数，高峰准时到来时策略 0 以 1.50 元通过。高峰推迟 60 秒时，该策略只按时完成 720 条，期末还有 90 条积压，此时策略 4 以 2.00 元通过。

加上 `--csv` 后程序向标准输出写入表头和 40 行明细。可在[推理成本对照台](https://adamw199112.github.io/AI_infra/labs/unit-cost.html)使用相同的高峰延迟和单价，按 `policy` 与 `slot` 对照两份导出结果。检查每种策略的 `served` 总和加上最后一桶的 `queue` 是否为 1,260，再核算按时完成量 `sameSlot` 和逐桶费用 `slotCostCNY`。合成负载和线性分摊的费用只用于比较策略，实际部署需按实测吞吐、启动耗时与计费规则重算。

## 第五期性能工程

### 第 61 至 68 课的标准库练习

从仓库根目录运行下列程序。只需 Python 3.10+，无需 CUDA、Triton、Nsight 或训练集群。练习用构造的输入检查线程映射、访存地址、调参规则与时间线。

```bash
python3 examples/lessons/61_block_reduce.py
python3 examples/lessons/62_tiled_transpose.py
python3 examples/lessons/63_grouped_gemm.py
python3 examples/lessons/64_kernel_tuning.py
python3 examples/lessons/65_nsight_timeline.py
python3 examples/lessons/66_nsight_counters.py
python3 examples/lessons/67_gradient_buckets.py
python3 examples/lessons/68_overlap_replay.py
```

### 第 61 至 62 课的 CUDA 程序

[第 61 课](../docs/articles/block-reduce.md)的两级归约见 [block_reduce.cu](gpu/block_reduce.cu)，第 62 课的三种转置实现见 [transpose.cu](gpu/transpose.cu)。两段代码均已通过 nvcc 编译。编译需要 CUDA Toolkit，执行还需要兼容的 NVIDIA GPU 和驱动。

```bash
nvcc -O3 -lineinfo examples/gpu/block_reduce.cu -o block_reduce
nvcc -O3 -lineinfo examples/gpu/transpose.cu -o transpose
./block_reduce
./transpose 35 37
compute-sanitizer --tool memcheck ./transpose 35 37
./transpose 1000 1024
```

归约程序应输出 `sum = 503506`。检查两组转置形状的三个内核均显示 `PASS`，并确认内存检查无报错。每个转置内核预热 5 次，再用 CUDA Event 记录连续 50 次启动的平均耗时。有效带宽按矩阵一次逻辑读取和写回计算，缓存命中也会影响结果。

### 第 63 至 64 课的 Triton GEMM

使用前文第 21 至 28 课的 CPU 环境运行[分组矩阵乘法](gpu/grouped_gemm.py)。解释器按 4 种输入形状、4 组配置执行 16 次检查，包含行、列和 K 维都不整除的情况。每次先将输出填成 NaN，再与 PyTorch FP32 参考结果逐元素对照。

```bash
TRITON_INTERPRET=1 python examples/gpu/grouped_gemm.py
```

这 16 项检查已通过，四组配置也已针对 SM80 完成离线编译。若要比较行优先和分组顺序的实际速度，在独立的 CUDA 版 PyTorch 与 Triton 环境中运行，确保没有设置 `TRITON_INTERPRET`。

```bash
python examples/gpu/grouped_gemm.py
python examples/gpu/grouped_gemm.py --bench
```

`--bench` 增加 M、N、K 为 2,049、1,537、1,025 的检查。通过后再预热、正序和逆序各测一轮，按 p20、p50、p80 打印毫秒耗时。比较同一块高度下两种遍历顺序的结果。第五期未提供 GPU 真机性能数据，解释器和离线编译不能验证设备上的速度。

### 第 65 至 66 课的性能剖析

用前面编译的 `transpose` 作为分析对象，先检查三种实现的正确性。程序把三个内核放在同一条流上，第 65 课对照的并行分支只出现在教学时间线里。采集真实数据需要安装 Nsight Systems 和 Nsight Compute，并具备设备所需的性能计数器访问权限。

- [内核快了四倍，整步为什么只快了 40 微秒？](../docs/articles/nsight-timeline.md) 先看提交时刻、并行分支与汇合点，找出决定结束时间的依赖。
- [怎样用 Nsight Compute 检验转置的访存假设？](../docs/articles/nsight-counters.md) 再按内核名比较全局访存和共享内存指标，保留采样命令、设备型号、软件版本及输入形状。

剖析会改变运行条件。最后关闭分析工具，重新执行 `./transpose 1000 1024`，将独立计时与剖析记录分开保存。

### 第 67 至 68 课的通信回放

[overlap.py](performance/overlap.py) 用标准库模拟两个进程、六份梯度和一条通信流。`--bucket` 可选每桶 1、2、3、6 份梯度，`--latency` 为每桶启动时间，`--lag` 为第二个进程的启动时差，时间单位均为微秒。

```bash
python3 examples/performance/overlap.py
python3 examples/performance/overlap.py --bucket 2 --latency 800 --lag 1000
python3 examples/performance/overlap.py --bucket 2 --latency 800 --lag 1000 --csv > overlap.csv
```

第二条命令中，较慢进程在 7,000 微秒时结束反向传播，最后一个桶在 9,000 微秒时完成。通信总计 6,000 微秒，反向结束后仍需等待 2,000 微秒。可在[梯度通信时间线](https://adamw199112.github.io/AI_infra/labs/overlap.html)设置相同参数，导出 CSV，按桶编号逐行核对 `ready_us`、`start_us` 和 `end_us`。这些时间来自教学模型，未运行实际的 NCCL 集合通信。

## 第六期分布式训练

### 第 69 至 76 课的标准库练习

以下八个程序只需 Python 3.10+。可先手算并行组成员、分片占用和恢复位置，再与输出对照。

```bash
python3 examples/lessons/69_megatron_mesh.py
python3 examples/lessons/70_pipeline_batches.py
python3 examples/lessons/71_fsdp_lifecycle.py
python3 examples/lessons/72_fsdp_peak.py
python3 examples/lessons/73_mixed_precision.py
python3 examples/lessons/74_loss_scaling.py
python3 examples/lessons/75_checkpoint_state.py
python3 examples/lessons/76_restart_verification.py
```

### 准备 PyTorch CPU 环境

以下三个实验使用 Linux、Python 3.12 和带 Gloo 的 PyTorch 2.8.0+cpu，可复用前面的 CPU 环境。若要独立安装，在仓库根目录执行下列命令。安装后无需下载模型或训练数据。双进程实验需要本机进程间通信和可用的本地端口。

```bash
python3.12 -m venv .venv-training
source .venv-training/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install numpy==1.26.4
```

### 第 71 至 72 课的 FSDP2 分片验证

```bash
OMP_NUM_THREADS=1 torchrun --standalone --nproc-per-node=2 examples/training/fsdp_cpu.py
```

[fsdp_cpu.py](training/fsdp_cpu.py) 用两个 Gloo 进程对同一个小模型执行一步 AdamW 更新。首层本地 FP32 权重为 8 × 16，进入分组前向后可看到 16 × 16 的完整 BF16 权重。反向结束后，梯度和优化器的两个矩在本地都是 8 × 16 的 FP32 分片。两个进程都应打印 `updated`。这验证了参数的收集、重分片和更新，第 72 课的显存峰值另按教学模型估算。

### 第 73 至 74 课的混合精度与跳步

```bash
python examples/training/amp_step.py
```

[amp_step.py](training/amp_step.py) 使用 BF16 线性层输出、FP32 可训练参数和两个微批次。它特意启用 CPU GradScaler，在第二次尝试反缩放之前注入无穷值。四次尝试的 `updated` 依次为 1、0、1、1，权重在第二次保持 0.75，最后约为 0.25。实验检查累积、反缩放、范数裁剪和更新顺序。网页中的八次标量回放只做 FP16 范围预警，与这个故障注入实验使用不同输入。

### 第 75 至 76 课的检查点与断点恢复

[restart.py](training/restart.py) 直接用 Python 启动。它在中断前后分别通过 `spawn` 创建两个 CPU DDP 进程，使用临时目录保存本次实验的数据，退出后清理。默认每 4 步保存一次，第 10 步完成后停止。恢复时只接受有提交标记且两个进程文件都存在的检查点。

```bash
python examples/training/restart.py
python examples/training/restart.py --state complete
python examples/training/restart.py --state missing
python examples/training/restart.py --failure 2
```

|运行条件|恢复到已完成步|下一步|下一个样本编号|需重放步数|
|---|---:|---:|---:|---:|
|默认，第 8 步文件齐全但未提交|4|5|32|6|
|`--state complete`，第 8 步已提交|8|9|64|2|
|`--state missing`，第 8 步缺一个进程文件且未提交|4|5|32|6|
|`--failure 2`，还没有检查点|0|1|0|2|

每个进程每步读 4 个样本，两个进程合计 8 个，编号从 0 开始。默认保留第 1–4 步，重放第 5–10 步，再执行第 11、12 步。程序将第 12 步的模型、优化器、学习率调度器、各进程随机数状态和样本游标与连续训练逐项比较。看到 `PASS ranks=2 model optimizer scheduler rng cursor` 表示在本实验的确定性设置下结果一致。

若只想核对[断点恢复实验](https://adamw199112.github.io/AI_infra/labs/recovery.html)的计划，下面的命令只依赖标准库。将 `interval`、`failure` 和 `state` 设成与网页相同的值，核对每行样本范围和 `keep`、`replay`、`new` 标记。

```bash
python3 examples/training/restart.py --interval 4 --failure 10 --state pending --csv > recovery.csv
```

`--csv` 只计算计划，不执行训练或读写检查点。完整实验仅覆盖固定双进程、合成数据和本机文件系统。改变进程数、异步写入、真实节点故障及跨设备数值一致性需要另行验证。

## 第七期编译器实验

### 第 77 至 84 课的标准库练习

无需安装框架。从仓库根目录执行，分别观察图中断、缓存命中、中间结果、读写量、值依赖、优化顺序、拐点梯度和编译成本。

```bash
python3 examples/lessons/77_dynamo_graph.py
python3 examples/lessons/78_shape_guards.py
python3 examples/lessons/79_aot_autograd.py
python3 examples/lessons/80_inductor_fusion.py
python3 examples/lessons/81_mlir_ssa.py
python3 examples/lessons/82_mlir_passes.py
python3 examples/lessons/83_compiler_accuracy.py
python3 examples/lessons/84_compile_cost.py
```

### CPU 编译环境

下列命令在 Linux x86-64、Python 3.12.14、PyTorch 2.8.0+cpu 和 g++ 14.2.0 下验证。Inductor 需要支持 OpenMP 的 C++ 编译器、Python 开发头文件与可写的编译目录。如果已按第六期配置相同的 PyTorch CPU 环境，可直接复用。

```bash
python3.12 -m venv .venv-compiler
source .venv-compiler/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
g++ --version
export TORCHINDUCTOR_COMPILE_THREADS=1 OMP_NUM_THREADS=1
```

### 第 77 至 80 课的 FX 图与生成代码

```bash
python examples/compiler/capture.py
python examples/compiler/capture.py --brief --mixed
TORCH_LOGS=guards,recompiles,graph_breaks python examples/compiler/capture.py --brief 2>guards.log
TORCHINDUCTOR_CACHE_DIR="$(mktemp -d)" TORCH_LOGS=aot_graphs,output_code \
  python examples/compiler/inductor.py 2>inductor.log
```

- [capture.py](compiler/capture.py) 使用一个直接返回 FX 图执行函数的后端。八次输入全为 FP32 时，静态和动态模式分别请求后端 5 次、2 次。第 5、6 次切换为 FP64 后，两种策略分别触发 7 次、4 次。记录只针对本例和所测版本。
- [inductor.py](compiler/inductor.py) 比较单输出与双输出，分别用无梯度推理和训练前向、反向验证结果。日志中搜索 `cpp_fused`、`le` 和 `Backward`，结合第 79、80 课对照 C++ 循环与保留的中间值。复用磁盘缓存有时不再打印生成记录，因此命令指定全新的目录。

### 第 81、82 课的独立 MLIR 实验

这个实验只需 LLVM 的 MLIR 工具。测试使用 Debian 的 `mlir-19-tools`，工具版本 19.1.7。不同发行版可能省略命令末尾的 `-19`。

```bash
mlir-opt-19 --version
mlir-opt-19 examples/compiler/rewrite.mlir --canonicalize --cse
mlir-opt-19 examples/compiler/rewrite.mlir --cse --canonicalize
```

检查[输入程序](compiler/rewrite.mlir)中的两条乘法在每次变换后是否仍然存在。前一条命令得到 1 乘 1 加，后一条得到 2 乘 1 加。[第 82 课](../docs/articles/mlir-passes.md)还有一段可直接执行的 CPU 验证脚本，使用 `mlir-cpu-runner-19` 比较原程序和两种管线在 8 个输入下的结果。

### 第 83、84 课的正确性与计时

```bash
python examples/compiler/accuracy.py
TORCHINDUCTOR_CACHE_DIR="$(mktemp -d)" python examples/compiler/benchmark.py --csv rounds.csv
```

[accuracy.py](compiler/accuracy.py) 用同一个 ReLU 函数验证连续、转置和单行输入的输出及梯度。最后一行专门比较 ReLU 与 clamp_min 对拐点的约定，两个梯度应分别为 0 和 2。

[benchmark.py](compiler/benchmark.py) 在 CPU 上单独测包装与首次调用，再交替计时两种路径。默认 `--elements 262144 --rounds 20 --repeats 100`。`rounds.csv` 记录每轮先运行的路径和两组平均耗时，单位为纳秒。可对照[示例记录](compiler/cpu-rounds.csv)和[摘要](compiler/cpu-run.txt)。把本机的 `eager_us`、`warm_us`、`extra_us` 依次填入[编译成本计算器](https://adamw199112.github.io/AI_infra/labs/compile-cost.html)，选择实际调用次数。实验导出的关键点 CSV 给出模型的累计时间，与本机采集的逐轮计时分开保存。

空的 Inductor 缓存目录用于观察首次调用，会保留本次运行生成的文件。需要测热缓存时，给两次独立进程设置相同的 `TORCHINDUCTOR_CACHE_DIR`，并记录其余依赖和输入是否一致。不要把 CPU 测量当成 GPU 性能结论。

## 第八期集群网络实验

### 第 85 至 92 课的标准库练习

在仓库根目录运行。以下脚本与文章中的代码一一对应，不需要 GPU 或 RDMA 网卡。

```sh
python3 examples/lessons/85_ib_roce.py
python3 examples/lessons/86_incast_queue.py
python3 examples/lessons/87_rdma_queues.py
python3 examples/lessons/88_gpudirect.py
python3 examples/lessons/89_nccl_topology.py
python3 examples/lessons/90_nccl_tests.py
python3 examples/lessons/91_gloo_timing.py
python3 examples/lessons/92_arrival_analysis.py
```

### 第 88 课的分块传输模拟

```sh
python3 examples/network/pipeline.py --chunks 4 --direct 20
python3 examples/network/pipeline.py --chunks 4 --direct 12 --csv > pipeline.csv
```

先看第一条命令的最后一行。模型将 16 MB 消息拆成四块，主机中转用 1,132 μs，假设直传速率为 20 GB/s 时用 808 μs。第二条命令把直传速率降到 12 GB/s，打开 CSV，找到最后一块的结束时间。直传用时变为约 1,341.333 μs，中转时间不变。试着改变分块数，观察启动开销和流水线重叠如何影响结果。

### 第 90 课的 NCCL 报告解析

```sh
python3 -I examples/network/read_nccl.py
python3 -I examples/network/read_nccl.py /path/to/run.txt --ranks 8
```

第一条命令用[合成样本](network/nccl-sample.txt)演示表头、校验和带宽列的读法。第二条命令需要自行提供完整的 `all_reduce_perf` 输出，并将 `--ranks` 改为参测进程或设备的实际 rank 数。脚本只支持 nccl-tests v2.17.6 单组、按倍数扫描、启用校验的 `float sum` 双模式 13 列文本。它先检查扫描范围、单位和两列 `#wrong`，再展示带宽。脚本不会启动 NCCL，也没有在 GPU 集群上实测这份样本。

### 第 91、92 课的 Gloo 实测与复算

只复算[现成记录](../docs/.vitepress/theme/gloo-trace.json)时，Python 标准库就够了。

```sh
python3 examples/network/arrival.py
python3 examples/network/arrival.py --bytes 4096 --late 1 --csv > late1.csv
```

第一条命令按组汇总到达差、最后进入至最后返回的时长和整个通信窗口，三列分别取中位数，单位为微秒。第二条命令保留 15 轮的纳秒数据，可与[时间线](https://adamw199112.github.io/AI_infra/labs/arrival.html)在相同条件下导出的 CSV 比较。`--late -1` 表示不加延迟，`0` 或 `1` 表示对应 rank 进入前等待 5 ms。4 KiB 消息下，未加延迟和 Rank 1 晚进两组的窗口中位数分别是 595.256 和 5,652.466 μs。

要重新采样，在带有回环接口 `lo` 的 Linux 主机上准备 Python 3.12 和 CPU 版 PyTorch。选择尚不存在的输出文件名，以保留每次采样。

```sh
python3.12 -m venv .venv-network
source .venv-network/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
OMP_NUM_THREADS=1 torchrun --standalone --nproc-per-node=2 examples/network/gloo_trace.py my-trace.json
python examples/network/arrival.py my-trace.json
```

两个进程分别以 1 和 2 填充 FP32 张量，每轮核对求和结果为 3。4 KiB、256 KiB、4 MiB 各预热 5 轮，每种大小交替运行三种延迟条件，各 15 轮，共 135 轮正式记录。时间戳来自同一主机的单调时钟，含进程调度和 Gloo 开销。多机测试还需要处理时钟对齐和硬件路径差异，不能从这里推算 RDMA 带宽。

## 第九期数据管线实验

### 第 93 至 100 课的标准库练习

从仓库根目录运行下列程序。先核对每个样本的去向，再比较准备、预取和训练三个环节的用时。

```sh
python3 examples/lessons/93_data_shards.py
python3 examples/lessons/94_distributed_sampler.py
python3 examples/lessons/95_loader_workers.py
python3 examples/lessons/96_async_prefetch.py
python3 examples/lessons/97_storage_layout.py
python3 examples/lessons/98_shared_storage.py
python3 examples/lessons/99_loader_timing.py
python3 examples/lessons/100_input_throughput.py
```

### 第 97 课的文件打包实验

```sh
python3 -I examples/data/pack.py
python3 -I examples/data/pack.py --samples 17 --group 4
```

[打包程序](data/pack.py)在临时目录生成变长记录，比较独立文件和带索引的分片，逐条核对内容与顺序。默认 256 条记录共 2 MiB，每次顺读 16 条时只需 16 次数据读取。若逐条随机读取，合包后仍有 256 次读取。第二条命令的最后一组只有一条记录。统计的是应用程序发起的调用，页缓存、预读和远程存储会改变底层请求数。

### 第 99、100 课的计时记录

复算[本机实测数据](../docs/.vitepress/theme/loader-trace.json)只需 Python 标准库。

```sh
python3 examples/data/analyze.py
python3 examples/data/analyze.py --trial 1
python3 examples/data/analyze.py --workers 2 --prefetch 1 --trial 1 --csv > trial1.csv
```

第一条汇总三次重复，第二条只看第一轮。第三条导出 [DataLoader 吞吐回放](https://adamw199112.github.io/AI_infra/labs/loader-trace.html)的默认组，可与网页导出的 36 行逐批比较。`first_id` 是批内第一条样本的编号，`wait_ns` 与 `consumer_ns` 分别记录等待和消费耗时，相加等于 `total_ns`。同步加载配置没有预取系数，CSV 对应字段留空。

重新采样需要 PyTorch。下列命令适用于装有 Python 3.12 的 Linux 主机，也可复用第八期的 CPU 环境。给新记录选择未使用的文件名，避免覆盖已有结果。

```sh
python3.12 -m venv .venv-loader
source .venv-loader/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
OMP_NUM_THREADS=1 python examples/data/measure.py my-loader.json
python examples/data/analyze.py my-loader.json
```

[采集程序](data/measure.py)每轮测试四种配置。对照组用主进程读取，另外三组的 `(num_workers, prefetch_factor)` 分别为 `(1, 2)`、`(2, 1)`、`(2, 4)`。每组独立运行三次，每次 4 批预热、36 批计时，每批 4 个样本。各次均检查 160 个 ID 完整有序，正式计时共 432 批。

实验读取本机临时文件，每条记录 4 KiB，读取后等 2 ms。第 9、21、33 个计时批次首条样本各额外等 20 ms。主进程每批核对编号并以 6 ms 休眠模拟消费。实测结果包含进程调度、队列和计时开销。比较时请保留三次重复，分别报告启动、计时窗口和波动。真实训练需另测 GPU 计算、主机到设备的传输、存储负载和内存占用。

## 第十期集群调度实验

在仓库根目录运行以下练习。只需 Python 3.10+，无需 GPU、集群账号或客户端。

```bash
python3 examples/lessons/101_job_lifecycle.py
python3 examples/lessons/102_slurm_backfill.py
python3 examples/lessons/103_gpu_sharing.py
python3 examples/lessons/104_topology_placement.py
python3 examples/lessons/105_gang_admission.py
python3 examples/lessons/106_queue_admission.py
python3 examples/lessons/107_tenant_quota.py
python3 examples/lessons/108_scheduler_replay.py
```

### 复算第 108 课的队列决策

[回放程序](scheduling/replay.py)默认读取 [13 份模拟作业](../docs/.vitepress/theme/jobs.json)。资源池有 8 张卡，起始为空，A、B 各有 4 张名义配额。每次遇到结束或到达事件，先归还卡，再加入新作业，最后反复从两队能启动的队首中选取作业。每队按到达时刻、ID 字符串升序排队，运行中不抢占。

```bash
python3 -I examples/scheduling/replay.py
python3 -I examples/scheduling/replay.py --policy borrow --quota-a 4 --delay-b 0 --csv > borrow.csv
python3 -I examples/scheduling/replay.py --delay-b 4
```

第一条命令比较三种策略。分配率按总占卡时间 138 GPU·分钟除以 8 张卡乘以最后完成时刻计算。它无法反映 GPU 的计算繁忙程度。

|策略|全部完成 / 分|分配率|A 最长等待 / 分|B 最长等待 / 分|
|---|---:|---:|---:|---:|
|`fixed` 固定配额|29|59.48%|18|3|
|`shared` 共享先到|21|82.14%|8|9|
|`borrow` 配额优先借用|21|82.14%|9|7|

第二条命令导出逐作业明细。打开[多租户队列回放](https://adamw199112.github.io/AI_infra/labs/tenants.html)，保持默认值，点「导出作业 CSV」。按 `id` 核对到达 `arrival`、启动 `start`、完成 `end` 和等待 `wait`。例如 B3 在第 2 分钟到达、第 9 分钟启动，等了 7 分钟。只传 `--csv` 时默认导出 `borrow`。

第三条命令把团队 B 的所有到达时刻推迟 4 分钟。共享先到此时在第 18 分钟完成，两队最长等待均为 6 分钟。再改变 `--quota-a`（2–6 张，其余归 B）和 `--delay-b`（0–8 分钟），观察哪种规则满足第 108 课的三个上限。

### 替换作业清单

可以把以下内容保存为 `jobs-demo.json`，运行 `python3 -I examples/scheduling/replay.py jobs-demo.json`。文件只供本地程序读取，网页保留课内数据。

```json
[
  {"id":"A1","arrival":0,"gpus":2,"duration":5},
  {"id":"B1","arrival":1,"gpus":1,"duration":2}
]
```

输入为含 1–200 个对象的 JSON 数组。每项只含上面的四个字段。`id` 用团队字母 A 或 B 加 1–6 位不以零开头的正整数，同一文件中不可重复。其余字段均取整数，`arrival` 为 0–10000 分钟，`gpus` 为 1 或 2 张，`duration` 为 1–1000 分钟。示例中两份作业都无需等待，三种策略均在第 5 分钟完成，分配率 30%。

回放假设所有卡同型、作业时长固定且无启动开销。用历史记录练习时，请先移除用户和项目标识，检查是否遗漏跨窗口仍在运行的作业。线上队列的优先级、拓扑约束和抢占规则需要另行验证。

## 第十一期后训练实验

八个练习只需 Python 3.10+ 标准库。在仓库根目录执行，不会下载模型或占用 GPU。

```bash
python3 examples/lessons/109_sft_labels.py
python3 examples/lessons/110_sequence_packing.py
python3 examples/lessons/111_lora_budget.py
python3 examples/lessons/112_qlora_memory.py
python3 examples/lessons/113_dpo_pairs.py
python3 examples/lessons/114_rlhf_loop.py
python3 examples/lessons/115_grpo_groups.py
python3 examples/lessons/116_post_training_replay.py
```

### 从对话到训练批次

- [监督标签检查器](https://adamw199112.github.io/AI_infra/labs/labels.html)中，打包两条对话后保持助手回答和结束符监督。隔离注意力前后都应有 5 个目标，跨对话可见对数从 42 降到 0。
- [微调显存预算](https://adamw199112.github.io/AI_infra/labs/adapters.html)中，32 层、秩 16、长度 2,048 时，BF16 和四位基座分别合计 17.164 和 7.620 GiB。各分项按教学假设估计，实际训练还需测量峰值。
- [偏好数据追踪](https://adamw199112.github.io/AI_infra/labs/preference.html)中，保持 β 为 0.1，交换回答顺序后损失从 0.598139 变为 0.798139。预计算参考分数可以减少在线前向计算，不改变本例的损失。

### 用同一份记录回放六批采样

[回放程序](post_training/replay.py)与[网页实验](https://adamw199112.github.io/AI_infra/labs/rollout.html)使用[同一份模拟记录](../docs/.vitepress/theme/rollouts.json)。每个提示词按顺序取前 4 条回答，生成卡逐条接活。打分固定 2 秒，训练端按批处理，窗口内可与下一批生成重叠。每两批同步一次，末尾计入最后的同步。

```bash
python3 -I examples/post_training/replay.py
python3 -I examples/post_training/replay.py --cards 4 --csv > rollout.csv
python3 -I examples/post_training/replay.py --cards 4 --interval 3
python3 -I examples/post_training/replay.py --cards 4 --interval 3 --limit 2
```

第一行比较三种分配，后两行改变同步间隔和允许的版本差。默认四张生成卡、四张训练卡共用 185 秒，接收 60 条，更新 6 次。改成每三批同步、版本差上限仍为 1 时只用 129 秒，丢掉了 20 条过期回答。上限放宽到 2 后接收 60 条，用时 160 秒。放宽条件还需要验证更新稳定性和模型质量。

|参数|可选范围|含义|
|---|---|---|
|`--cards`|2、4、6|生成卡数，其余用于训练。省略时打印全部方案，导出时默认 4 张|
|`--size`|2、4、8|每个提示词取前几条回答，默认 4|
|`--interval`|1、2、3|每几批同步一次，默认 2|
|`--sync`|0–24|一次同步耗费的秒数，默认 4|
|`--limit`|0、1、2|训练开始前允许的最大策略版本差，默认 1|
|`--csv`|开关|把逐批明细写到标准输出|

在网页点「重置」后导出 CSV，与第二行生成的 `rollout.csv` 按 `batch` 对齐。所有时刻均为从回放起点算起的秒数。

- `source` 和 `version` 分别是采样版本、训练端处理本批前的版本。两者之差 `lag = version - source` 超过上限时，丢弃剩余回答。
- `start`、`generated`、`scored` 记录生成起点、生成结束和打分完成。`train`、`end` 记录训练端处理起止。未发生更新时两者相同。`sync_end` 留空表示该批之后没有同步。
- `uniform` 是组内奖励全相同而被剔除的回答数，`expired` 是剩余回答中过期的条数，`accepted` 是真正参与更新的条数。三者之和应等于本批提示词数乘组大小。`work` 是接收回答的生成秒数之和，在这个模型里作为训练工作量的近似。

### 用一批自定义输入复核边界

将以下内容保存为 `one-batch.json`，执行 `python3 -I examples/post_training/replay.py one-batch.json --cards 4 --csv`。

```json
[
  [
    {"seconds":[2,4,3,11],"rewards":[1,0,1,0]},
    {"seconds":[4,3,6,3],"rewards":[1,1,1,1]}
  ]
]
```

第 11 秒生成结束，第 13 秒打完分。第二组四条全同分，只有第一组进入更新。工作量为 20，训练耗时 7 秒，最后一次同步完成于第 24 秒。把第一组奖励也改成全 1，检查程序是否跳过更新，同时仍计算生成、打分和同步。

输入的最外层是 1–200 批，每批 1–64 个提示词组。每组只含 `seconds` 和 `rewards` 两个等长数组，长度在选定组大小与 8 之间。耗时为 1–3,600 的整数秒，奖励为整数 0 或 1。自定义输入仅用于本地程序。若用真实日志，请先去除提示词、回答和用户标识，另行记录原始时间精度、打分过程和实际的权重传输耗时。

## 第十二期模型评测实验

第 117–124 课使用合成记录。在仓库根目录用 Python 3.10+ 运行以下练习，只需标准库，无需下载模型、调用评测服务或连接 GPU。

```bash
python3 -I examples/lessons/117_eval_manifest.py
python3 -I examples/lessons/118_eval_reproducibility.py
python3 -I examples/lessons/119_answer_scoring.py
python3 -I examples/lessons/120_pass_at_k.py
python3 -I examples/lessons/121_judge_order.py
python3 -I examples/lessons/122_paired_bootstrap.py
python3 -I examples/lessons/123_eval_slices.py
python3 -I examples/lessons/124_release_check.py
```

### 先核对哪些记录可以比较

- [评测清单对照](https://adamw199112.github.io/AI_infra/labs/manifest.html)中，缺失与重复的示例只有 Q1、Q3 能对齐。若只改评分规则，这两题可以沿用原始输出重新评分，另外三题需要重新生成。
- [多次采样计分](https://adamw199112.github.io/AI_infra/labs/pass-k.html)中，规范化匹配下三题各有 2、1、2 次命中。每题从四次尝试中任选两次，pass@2 为 13/18，约 72.22%。三题均取前两条会覆盖全部题目。超时与解析失败都计入尝试次数。
- [配对评测与裁判偏差](https://adamw199112.github.io/AI_infra/labs/paired.html)中，八次换序对照需要复核第 4、5、7、8 题。重采样使用另一份 100 题记录。种子为 42 时，正确率差值为 +2 个百分点，按题抽样的 95% 区间为 −7 到 +11 个百分点，按关联题组抽样为 −15 到 +20 个百分点。

### 复算第 123、124 课的发布报告

[本地程序](evaluation/regression.py)与[发布前的回归检查](https://adamw199112.github.io/AI_infra/labs/regression.html)使用同一份 [60 题记录](../docs/.vitepress/theme/evaluation.json)。每题有基线和候选各一次判定，另有候选的响应时间与费用。运行以下命令可以读取默认报告、导出两份 CSV，再单独改变关键业务的流量占比。

```bash
python3 -I examples/evaluation/regression.py
python3 -I examples/evaluation/regression.py --csv summary > summary.csv
python3 -I examples/evaluation/regression.py --csv detail > detail.csv
python3 -I examples/evaluation/regression.py --weight 60
```

默认结果如下。总分要求候选的加权正确率不低于基线。各组先核对最少题数，够数才检查下降幅度。延迟和费用分别与上限比较，恰好等于上限也通过。

|范围|题数|流量占比|基线正确率|候选正确率|变化（百分点）|结论|
|---|---:|---:|---:|---:|---:|---|
|常规问答 `faq`|40|60%|65%|85%|+20|通过|
|关键业务 `key`|20|40%|80%|65%|−15|证据不足|
|整体 `overall`|60|100%|71%|77%|+6|未通过|

关键业务只有 20 题，少于默认要求的 25 题。每千次费用为 21 元，低于 25 元上限，但加权 P95 为 1,040 毫秒，超过 900 毫秒。只要一项未通过，整体就未通过。若没有未通过项，但有组的题数不够，整体为「证据不足」。程序把结论写到报告中，正常退出表示计算完成，发布流程还要读取结论。

第四条命令把关键业务权重改为 60%，两组各自的答题结果不变。加权总分从 74% 降到 73%，加权 P95 变为 1,060 毫秒，每千次费用为 24 元。实际验收应提前固定流量分布和阈值。

|参数|可选值|默认值和含义|
|---|---|---|
|`--weight`|10–90，步长 5|关键业务占 40%，其余归常规问答|
|`--minimum`|10、20、25、40|每组至少 25 题|
|`--drop`|0–20，步长 5|每组正确率最多下降 5 个百分点|
|`--latency`|800–1,200，步长 20|加权 P95 上限 900 毫秒|
|`--cost`|15–30 的整数|每千次请求费用上限 25 元|
|`--csv`|`summary`、`detail`|省略时显示文字报告，指定后把汇总或逐题明细写到标准输出|

### 从逐题 CSV 核对汇总

在网页重置参数，导出汇总与明细。将它们分别与 `summary.csv` 和 `detail.csv` 对照。以下步骤使用默认权重。

1. 按 `id` 对齐 60 条明细。`delta = candidate - base`，筛选 `delta = -1` 并按组核对汇总里的 `regressions`。常规问答有 F08、F35，关键业务有 K03、K07、K14、K19。
2. 明细中每道题的 `traffic_pct` 是组内均分后的百分数。常规问答每题 1.5，关键业务每题 2。分别对 `base`、`candidate` 乘这个数求和，得到 71 和 77。汇总中的 `wilson_low`、`wilson_high` 是各组候选正确率的 Wilson 95% 区间，评估新旧差值请用第 122 课的配对方法。
3. 按 `ms` 升序，累加 `traffic_pct`，首次达到或超过 95 的行是 K18，对应 1,040 毫秒。将 `milli_yuan` 乘以 `traffic_pct` 求和再除以 100，得到每千次费用 21 元。自定义清单若产生循环小数，复算时用组权重除以组内题数，避免明细中保留六位小数造成边界误差。

### 换成自己的 JSON

将下列示例保存为 `pairs-demo.json`，执行 `python3 -I examples/evaluation/regression.py pairs-demo.json`。加权正确率从 40% 升至 100%，P95 为 800 毫秒，每千次费用为 19.20 元。两组各只有一道题，结论为「证据不足」。

```json
[
  {"id":"F1","group":"faq","base":0,"candidate":1,"ms":500,"milli_yuan":12},
  {"id":"K1","group":"key","base":1,"candidate":1,"ms":800,"milli_yuan":30}
]
```

输入为含 2–10,000 个对象的 UTF-8 JSON 数组。每项只含以上六个字段，两个分组都要有记录。

- `id` 全局唯一，长度 1–32，以英文字母开头，后面可用英文字母、数字、下划线或短横线。`group` 为 `faq` 或 `key`。
- `base` 和 `candidate` 为整数 0 或 1，表示同一道题的基线与候选是否答对。不能使用 JSON 布尔值。
- `ms` 为 1–3,600,000 的整数，单位是毫秒。`milli_yuan` 为 0–1,000,000 的整数，单位是千分之一元。两列都记录候选单次请求。

自定义文件仅供本地脚本使用，网页保留教学记录。导入前应去除隐私信息，核对两次评测的题号、输入与计分规则，并明确超时请求怎样计分、计时和计费。脚本读取已配对的结果，不会补跑缺失请求或发布模型。
