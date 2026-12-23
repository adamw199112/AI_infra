export const repo = 'https://github.com/adamw199112/AI_infra'
export const sections = [
  { id:'foundations', title:'基础知识', brief:'模型原理与计算资源', task:'跟随一次补全请求，描述分词、计算、采样的过程，估算一份模型权重占用的空间。', color:'green', labs:['memory'] },
  { id:'gpu', title:'GPU 体系结构', brief:'并行计算与存储层次', task:'认识 SM、Warp 和 Tensor Core，追踪一块数据从显存到寄存器的路径。', color:'blue', labs:['architecture'] },
  { id:'optimization', title:'算子与性能优化', brief:'计算强度、矩阵乘法与优化', task:'计算矩阵乘法的算术强度，判断是算力还是带宽限制了吞吐量。', color:'purple', labs:['roofline'] },
  { id:'training', title:'分布式训练', brief:'多卡并行与通信机制', task:'根据显存瓶颈选择数据、张量或流水线并行。用纸笔画出两张卡交换的张量。', color:'orange', labs:[] },
  { id:'inference', title:'大模型推理', brief:'推理流程与 KV Cache', task:'区分首字延迟与生成速度，比较不同 KV 头数对缓存大小的影响。', color:'cyan', labs:['kv-cache'] },
  { id:'practice', title:'工程实践', brief:'部署规划与性能评估', task:'用前五个阶段的知识给一张 24 GiB 显卡做容量规划，找到可行的并发配置。', color:'rose', labs:['memory','kv-cache','roofline'] },
  { id:'deploy', title:'部署与压测', brief:'从模型文件到服务容量', task:'启动一个本地推理端点，固定输入和输出的长度，用首字延迟与有效吞吐量选择并发上限。', color:'green', art:'practice', labs:['memory'] },
  { id:'cuda', title:'CUDA 与性能分析', brief:'线程调度、访存与剖析', task:'写一个边界安全的 CUDA 内核，跟踪一次访存，区分时间线上的空闲和内核内部的瓶颈。', color:'blue', art:'gpu', labs:['warps','access'] },
  { id:'triton', title:'Triton 算子', brief:'归约、融合与矩阵分块', task:'用 Python 写出四种 GPU 算子。先核对尾块和精度，再用同一组输入比较内存流量与耗时。', color:'purple', art:'optimization', labs:['tiles','roofline'] },
  { id:'attention', title:'Attention 优化', brief:'在线归一化与分块计算', task:'从注意力公式出发，手算分母与加权和的更新，最后实现一个不写回完整分数矩阵的前向内核。', color:'orange', art:'foundations', labs:['flash'] },
  { id:'engine', title:'vLLM 推理引擎', brief:'分页、调度与前缀复用', task:'沿 vLLM V1 源码追踪一次请求，解释分配与释放缓存页的时机，用对照组验证前缀复用的收益。', color:'cyan', art:'inference', labs:['pages','kv-cache'] },
  { id:'collective', title:'多卡训练与通信', brief:'从环形归约到 ZeRO', task:'追踪一个梯度分片的路径，验证两进程训练结果，按每张卡的显存和互连预算选择分片阶段。', color:'rose', art:'training', labs:['ring'] },
  { id:'quant', title:'权重量化', brief:'分组、误差与校准', task:'先把 4 位权重打包，再改变分组和离群值。对照权重误差与层输出误差，解释两者的区别。', color:'green', art:'optimization', labs:['quantization'] },
  { id:'speculative', title:'推测解码', brief:'验证草稿与修正概率', task:'跟踪草稿第一次出错的位置。用三个候选词计算接受与补采概率，再估算验证不同草稿长度的成本。', color:'blue', art:'inference', labs:['sampling','draft-cost'] },
  { id:'inference-project', title:'推理优化实测', brief:'小模型的质量与延迟对照', task:'在 CPU 上训练一个双层 Transformer，比较五种权重表示和六种生成配置。复查原始数据，写出带有适用条件的选型结论。', color:'purple', art:'gpu', labs:['quantization','draft-cost'] },
  { id:'moe', title:'MoE 与专家并行', brief:'路由、负载与跨卡通信', task:'跟随 8 个 Token 经过 4 个专家，找出因容量不足而截断的副本，再算出分发与回传需要多少字节。', color:'orange', art:'training', labs:['routing'] },
  { id:'long-context', title:'长上下文优化', brief:'滑动窗口与上下文并行', task:'按层统计注意力配对数和 KV 缓存，比较全局与局部窗口，再把分片注意力还原成全局结果。', color:'cyan', art:'foundations', labs:['window'] },
  { id:'distributed-inference', title:'分布式推理', brief:'多卡布局与阶段分离', task:'给八张卡安排推理任务，判断何时值得把预填充与解码放在不同设备。用两个本地进程验证 KV 传输。', color:'rose', art:'practice', labs:['handoff'] },
  { id:'kubernetes', title:'GPU 调度与发布', brief:'资源约束与滚动更新', task:'给双卡 Pod 寻找可用节点，检查启动探针和就绪条件，判断没有空闲卡时如何安全发布新版本。', color:'green', art:'gpu', labs:['placement'] },
  { id:'observability', title:'推理服务监控', brief:'延迟、失败与错误预算', task:'将客户端记录和服务端指标对齐，合并两个副本的直方图，算出首字达标率和剩余错误预算。', color:'blue', art:'inference', labs:['slo'] },
  { id:'autoscaling', title:'弹性扩缩容', brief:'队列、冷启动与容量', task:'从队列指标推导期望副本数，逐步回放一次流量突增，找出扩容已触发但新副本还不能接单的时间段。', color:'purple', art:'training', labs:['elasticity'] },
  { id:'unit-economics', title:'成本与容量规划', brief:'按时交付与单位成本', task:'把启动中的 GPU 也计入成本。同一批请求分别采用四种策略，改变高峰时刻，比较按时交付的比例和账单。', color:'orange', art:'practice', labs:['unit-cost'] }
]
export const labs = [
  { id:'memory', title:'显存计算器', brief:'估算模型推理所需的显存', color:'green', article:'model-memory' },
  { id:'kv-cache', title:'KV Cache 计算器', brief:'比较上下文长度与并发的影响', color:'blue', article:'kv-cache' },
  { id:'roofline', title:'Roofline 可视化', brief:'定位算力和内存带宽瓶颈', color:'purple', article:'roofline' },
  { id:'architecture', title:'GPU 架构交互图', brief:'逐层探索 GPU 内部的计算与存储', color:'orange', article:'gpu-architecture' },
  { id:'warps', title:'GPU 线程调度模拟器', brief:'观察线程块驻留、Warp 发射与等待', color:'blue', article:'warp-occupancy', motion:true },
  { id:'access', title:'GPU 访存模拟器', brief:'按地址追踪扇区合并与共享内存冲突', color:'orange', article:'memory-access', motion:true },
  { id:'tiles', title:'GEMM 分块动画', brief:'逐块相乘，观察局部和如何累积', color:'purple', article:'triton-gemm', motion:true },
  { id:'flash', title:'FlashAttention 动画', brief:'跟踪最大值、归一化分母和输出如何更新', color:'green', article:'flash-attention', motion:true },
  { id:'pages', title:'KV Cache 分页模拟器', brief:'让两个请求共享、释放和重新使用物理块', color:'cyan', article:'paged-attention', motion:true },
  { id:'ring', title:'Ring AllReduce 模拟器', brief:'逐轮查看分片归约和结果收集', color:'rose', article:'ring-allreduce', motion:true },
  { id:'quantization', title:'量化误差实验室', brief:'拖动离群值，比较分组大小与量化误差', color:'green', article:'quantization-error', project:true },
  { id:'sampling', title:'推测采样校验器', brief:'拆开接受与补采概率，验证最终分布', color:'blue', article:'speculative-sampling', project:true },
  { id:'draft-cost', title:'草稿长度与延迟', brief:'对照接受概率、草稿成本与验证耗时', color:'purple', article:'draft-length', project:true },
  { id:'routing', title:'MoE 路由与专家负载', brief:'逐个追踪 Token 的去向，核算跨卡流量和被截断的副本', color:'orange', article:'expert-parallel', scaling:true },
  { id:'window', title:'滑动窗口与 KV 缓存', brief:'调整全局层与局部层的比例，对照注意力配对数和缓存容量', color:'cyan', article:'sliding-window', scaling:true },
  { id:'handoff', title:'KV 迁移成本计算器', brief:'改变带宽和复用比例，判断分离预填充与解码能否降低延迟', color:'rose', article:'prefill-decode-split', scaling:true },
  { id:'placement', title:'GPU 调度实验室', brief:'调整两台机器上的空闲卡数，找出双卡 Pod 排队的原因', color:'green', article:'gpu-scheduling', ops:true },
  { id:'slo', title:'首字延迟与错误预算', brief:'合并两组延迟直方图，把失败请求也算进服务目标', color:'blue', article:'latency-slo', ops:true },
  { id:'elasticity', title:'冷启动与扩容回放', brief:'逐段查看流量、就绪副本和积压，比较提前扩容的效果', color:'purple', article:'cold-start', ops:true },
  { id:'unit-cost', title:'推理成本对照台', brief:'对比四种容量策略，调整高峰到达时间并导出明细', color:'orange', article:'capacity-replay', ops:true }
].map(item => ({ ...item, link:'/labs/' + item.id + '.html' }))
export const labById = id => labs.find(l => l.id === id)
export const two = n => String(n).padStart(2, '0')
