# AI Infra Lab 代码实验

从仓库根目录运行。第 13 至 60 课在 `lessons/` 中各有一个只依赖 Python 3.10+ 标准库的小实验，使用教学输入。所有断言都可以离线执行。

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
