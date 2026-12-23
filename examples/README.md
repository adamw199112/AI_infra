# 第二期代码实验

从仓库根目录运行。`lessons/` 中每课一个只依赖 Python 3.10+ 标准库的小实验，使用教学输入。所有断言都可以离线执行。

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
