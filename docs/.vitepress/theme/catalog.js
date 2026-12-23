export const repo = 'https://github.com/adamw199112/AI_infra'
export const sections = [
  { id:'foundations', title:'基础知识', brief:'模型原理与计算资源', task:'跟随一次补全请求，描述分词、计算、采样的过程，估算一份模型权重占用的空间。', color:'green', labs:['memory'] },
  { id:'gpu', title:'GPU 体系结构', brief:'并行计算与存储层次', task:'认识 SM、Warp 和 Tensor Core，追踪一块数据从显存到寄存器的路径。', color:'blue', labs:['architecture'] },
  { id:'optimization', title:'算子与性能优化', brief:'计算强度、矩阵乘法与优化', task:'计算矩阵乘法的算术强度，判断是算力还是带宽限制了吞吐量。', color:'purple', labs:['roofline'] },
  { id:'training', title:'分布式训练', brief:'多卡并行与通信机制', task:'根据显存瓶颈选择数据、张量或流水线并行。用纸笔画出两张卡交换的张量。', color:'orange', labs:[] },
  { id:'inference', title:'大模型推理', brief:'推理流程与 KV Cache', task:'区分首字延迟与生成速度，比较不同 KV 头数对缓存大小的影响。', color:'cyan', labs:['kv-cache'] },
  { id:'practice', title:'工程实践', brief:'部署规划与性能评估', task:'用前五个阶段的知识给一张 24 GiB 显卡做容量规划，找到可行的并发配置。', color:'rose', labs:['memory','kv-cache','roofline'] }
]
export const labs = [
  { id:'memory', title:'显存计算器', brief:'估算模型推理所需的显存', color:'green', article:'model-memory' },
  { id:'kv-cache', title:'KV Cache 计算器', brief:'比较上下文长度与并发的影响', color:'blue', article:'kv-cache' },
  { id:'roofline', title:'Roofline 可视化', brief:'定位算力和内存带宽瓶颈', color:'purple', article:'roofline' },
  { id:'architecture', title:'GPU 架构交互图', brief:'逐层探索 GPU 内部的计算与存储', color:'orange', article:'gpu-architecture' }
].map(item => ({ ...item, link:'/labs/' + item.id + '.html' }))
export const labById = id => labs.find(l => l.id === id)
export const two = n => String(n).padStart(2, '0')
