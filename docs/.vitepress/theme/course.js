import { sections as topics, labs as experiments } from './catalog.js'
import { data as lessons } from './lessons.data.js'

// Keep each independently deployable set of lessons self-contained.
export const sections = topics.filter(s => s.id === 'practice' || lessons.some(l => s.id === l.section))
export const labs = experiments.filter(item => lessons.some(l => item.article === l.id))
export const level = lesson => lesson.level || '入门'


const tracks = [
  { title:'第一期', subtitle:'基础入门', topics:['foundations','gpu','optimization','training','inference','practice'], picks:[1,4,7,10] },
  { title:'第二期', subtitle:'进阶实战', topics:['deploy','cuda','triton','attention','engine','collective'], picks:[13,17,21,25,29,33] },
  { title:'第三期', subtitle:'推理优化', topics:['quant','speculative','inference-project','moe','long-context','distributed-inference'], picks:[37,40,43,45,48,51] },
  { title:'第四期', subtitle:'生产实践', topics:['kubernetes','observability','autoscaling','unit-economics'], picks:[53,55,57,59] },
  { title:'第五期', subtitle:'性能工程', topics:['cuda-kernels','triton-tuning','profiling','overlap'], picks:[61,63,65,67] },
  { title:'第六期', subtitle:'分布式训练', topics:['megatron','fsdp','precision','checkpoint'], picks:[69,71,73,75] },
  { title:'第七期', subtitle:'AI 编译器', topics:['dynamo','inductor','mlir','compile-eval'], picks:[77,79,81,83] },
  { title:'第八期', subtitle:'集群网络', topics:['fabric','rdma','nccl','comm-timing'], picks:[85,87,89,91] },
  { title:'第九期', subtitle:'数据管线', topics:['dataset','loader','storage-io','input-analysis'], picks:[93,95,97,99] },
  { title:'第十期', subtitle:'集群调度', topics:['batch-jobs','gpu-resources','gang','tenancy'], picks:[101,103,105,107] },
  { title:'第十一期', subtitle:'后训练', topics:['supervision','adapters','preference','rollouts'], picks:[109,111,113,115] },
  { title:'第十二期', subtitle:'模型评测', topics:['eval-data','scoring','paired-eval','regression'], picks:[117,119,121,123] }
]
export const series = tracks.map(track => {
  const stages = sections.filter(s => track.topics.includes(s.id))
  const reads = lessons.filter(l => track.picks.includes(l.order))
  const activities = labs.filter(l => track.topics.includes(lessons.find(a=>a.id===l.article)?.section))
  return { ...track, stages, reads, activities }
}).filter(t => t.stages.length)
export const seriesFor = id => series.find(t=>t.topics.includes(id))
