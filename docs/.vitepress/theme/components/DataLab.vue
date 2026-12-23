<script setup>
import { computed, ref } from 'vue'
import { RotateCcw, Download } from '@lucide/vue'
import { samplePlan, queuePlan, storagePlan, summarize, batchCsv } from '../data-pipeline.mjs'
import trace from '../loader-trace.json'

const {id}=defineProps({id:{type:String,required:true}})
const settings={
  sampler:{size:17,ranks:3,batch:2,dropSampler:false,dropBatch:false},
  prefetch:{depth:2,slow:20,compute:8,step:6},
  storage:{nodes:8,pack:1,bandwidth:2048,iops:2048},
  'loader-trace':{config:2,trial:1,step:21}
}
const hints={
  sampler:'保留 17 个样本，先打开采样器丢尾，再打开组批丢尾。为什么只少分了两个样本，最后却少用了五个？',
  prefetch:'把深度从 1 调到 3。第 6 批还会让训练等多久？再把每批计算缩短到 4 ms，看看深队列能否消除等待。',
  storage:'让 8 个节点同时读，把每请求的样本数从 1 调到 4。再增加到 16 个节点，继续打包能消除缺口吗？',
  'loader-trace':'对比两个 worker、不同预取系数的第 21 批。再切到第 2 次实验，找出等待最久的批次。'
}
const s=ref({...settings[id]})
const reset=()=>{s.value={...settings[id]}}
const fmt=(n,d=2)=>n.toLocaleString('en-US',{maximumFractionDigits:d})
const ms=ns=>fmt(ns/1e6,3)+' ms'
const pct=(n,d)=>100*n/d+'%'
const sam=computed(()=>samplePlan(s.value))
const queue=computed(()=>queuePlan(s.value))
const focus=computed(()=>queue.value.rows[s.value.step-1])
const store=computed(()=>storagePlan(s.value))
const needs=computed(()=>[
  {label:'带宽',need:store.value.mib,cap:s.value.bandwidth,unit:'MiB/s'},
  {label:'每秒请求数',need:store.value.requests,cap:s.value.iops,unit:'次/s'}
])
const configs=trace.runs.filter(r=>r.trial===1).map(r=>[r.workers,r.prefetch])
const label=([w,p])=>w ? w+' 个 worker · 预取 '+p : '主进程同步加载'
const runs=computed(()=>configs.map(([w,p])=>summarize(trace,w,p,s.value.trial)))
const active=computed(()=>runs.value[s.value.config])
const batch=computed(()=>active.value.rows[s.value.step-1])
const maxWait=computed(()=>Math.max(...runs.value.map(r=>r.peak.wait)))
const stats=computed(()=>{
  if(id==='sampler') return [['不同样本',sam.value.unique],['重复次数',sam.value.repeats],['遗漏样本',sam.value.missed.length]]
  if(id==='prefetch') return [['累计等待',queue.value.wait+' ms'],['计算时间',queue.value.busy+' ms'],['总耗时',queue.value.end+' ms']]
  if(id==='storage') return [['目标样本/s',fmt(store.value.goal)],['上限样本/s',fmt(store.value.limit)],['目标满足率',fmt(100*store.value.coverage)+'%']]
  return [['样本/秒',fmt(active.value.rate)],['等待占比',fmt(active.value.share)+'%'],['总耗时',ms(active.value.elapsed)]]
})
function download() {
  const link=document.createElement('a')
  link.href=URL.createObjectURL(new Blob([batchCsv(active.value.rows)],{type:'text/csv;charset=utf-8'}))
  link.download='loader-'+s.value.config+'-trial-'+s.value.trial+'.csv'
  link.click()
  setTimeout(()=>URL.revokeObjectURL(link.href),1000)
}
</script>

<template>
  <section class="data-lab">
    <div class="panel">
      <div class="between"><h2>实验参数</h2><button class="text-link" @click="reset"><RotateCcw :size="15"/>重置</button></div>
      <template v-if="id==='sampler'">
        <label>数据集大小 <b>{{s.size}}</b><input type="range" min="1" max="36" v-model.number="s.size"></label>
        <label>进程数<select v-model.number="s.ranks"><option v-for="n in [2,3,4]" :key="n">{{n}}</option></select></label>
        <label>每个进程的批大小<select v-model.number="s.batch"><option v-for="n in [2,3,4]" :key="n">{{n}}</option></select></label>
        <label class="toggle"><input type="checkbox" v-model="s.dropSampler">采样器丢尾</label>
        <label class="toggle"><input type="checkbox" v-model="s.dropBatch">组批丢尾</label>
      </template>
      <template v-else-if="id==='prefetch'">
        <label>预取深度 <b>{{s.depth}} 批</b><input type="range" min="1" max="6" v-model.number="s.depth"></label>
        <label>第 6 批准备时长 <b>{{s.slow}} ms</b><input type="range" min="4" max="36" step="4" v-model.number="s.slow"></label>
        <label>每批计算时长<select v-model.number="s.compute"><option v-for="n in [4,8,12]" :value="n" :key="n">{{n}} ms</option></select></label>
        <label>跟踪批次 <b>{{s.step}} / 12</b><input type="range" min="1" max="12" v-model.number="s.step"></label>
      </template>
      <template v-else-if="id==='storage'">
        <label>训练节点数<select v-model.number="s.nodes"><option v-for="n in [1,2,4,8,16,32]" :key="n">{{n}}</option></select></label>
        <label>每个请求的样本数<select v-model.number="s.pack"><option v-for="n in [1,4,16,64,256]" :key="n">{{n}}</option></select></label>
        <label>共享带宽上限<select v-model.number="s.bandwidth"><option v-for="n in [1024,2048,4096]" :key="n" :value="n">{{fmt(n)}} MiB/s</option></select></label>
        <label>每秒请求上限<select v-model.number="s.iops"><option v-for="n in [1024,2048,4096]" :key="n" :value="n">{{fmt(n)}} 次/s</option></select></label>
      </template>
      <template v-else>
        <label>加载配置<select v-model.number="s.config"><option v-for="(c,i) in configs" :key="i" :value="i">{{label(c)}}</option></select></label>
        <label>实验轮次<select v-model.number="s.trial"><option v-for="t in trace.trials" :key="t" :value="t">第 {{t}} 次</option></select></label>
        <label>回放批次 <b>{{s.step}} / {{trace.steps}}</b><input type="range" min="1" :max="trace.steps" v-model.number="s.step"></label>
        <button class="text-link" @click="download"><Download :size="16"/>导出逐批 CSV</button>
      </template>
      <div class="note"><b>动手试试</b>{{hints[id]}}</div>
    </div>

    <div class="panel report">
      <div class="data-stats" aria-live="polite">
        <div v-for="[k,v] in stats" :key="k">{{k}}<strong>{{v}}</strong></div>
      </div>
      <template v-if="id==='sampler'">
        <h2>每个进程拿到了哪些样本？</h2>
        <p>编号从 0 开始，关闭随机打乱。每个框是一批，虚线标出补齐的副本，划线表示组批时丢弃。</p>
        <div v-for="(lane,r) in sam.lanes" :key="r" class="rank">
          <b>Rank {{r}}</b>
          <span v-if="!lane.length">没有分到样本</span>
          <div v-for="(group,i) in lane" :key="i" class="pack">
            <span v-for="(x,k) in group" :key="k" :class="{pad:x.pad,skip:x.discard}" :aria-label="x.id+(x.pad?' 补齐':'')+(x.discard?' 丢弃':'')">{{x.id}}</span>
          </div>
        </div>
        <p class="note">采样器{{s.dropSampler?'丢弃 '+sam.trimmed:'补齐 '+sam.padded}} 个位置，组批再丢弃 {{sam.discarded}} 个位置。实际交付 <b>{{sam.used}} 个样本位置</b>，其中 {{sam.unique}} 个编号不同。</p>
        <h3>按原始编号检查</h3>
        <p>重复编号　{{sam.visits.flatMap((n,i)=>n>1?[i+'（共 '+n+' 次）']:[]).join('、')||'无'}}<br>遗漏编号　{{sam.missed.join('、')||'无'}}</p>
      </template>

      <template v-else-if="id==='prefetch'">
        <h2>生产与训练能重叠多久？</h2>
        <p>单个生产者按序准备，每批 4 ms，第 6 批用 {{s.slow}} ms。深度包含生产中和已经就绪但尚未取走的批次。</p>
        <div class="axis"><span>0 ms</span><span>{{queue.end}} ms</span></div>
        <div v-for="lane in ['准备','训练']" :key="lane" class="timeline">
          <b>{{lane}}</b>
          <div class="track" :class="{train:lane==='训练'}">
            <button v-for="r in queue.rows" :key="r.step" :aria-label="lane+'第 '+r.step+' 批'" :aria-pressed="s.step===r.step" @click="s.step=r.step"
              :style="{left:pct(lane==='准备'?r.start:r.take,queue.end),width:pct(lane==='准备'?r.ready-r.start:r.end-r.take,queue.end)}"><span>{{r.step}}</span></button>
          </div>
        </div>
        <p>点击色块查看该批。训练行的浅橙色区间为等数据的时间。</p>
        <div class="note"><b>第 {{s.step}} 批 · 等待 {{focus.wait}} ms</b>
          准备 {{focus.start}} – {{focus.ready}} ms，训练 {{focus.take}} – {{focus.end}} ms。{{focus.ready<focus.take?'就绪后在队列中停留 '+(focus.take-focus.ready)+' ms。':'准备完成后立刻取走。'}}
        </div>
        <h3>同一负载下的累计等待</h3>
        <div class="depths">
          <button v-for="d in 6" :key="d" :aria-pressed="s.depth===d" @click="s.depth=d">深度 {{d}}<b>{{queuePlan({...s,depth:d}).wait}} ms</b></button>
        </div>
        <p>这是有界队列模型。真实 DataLoader 还受多个 worker 的任务分配、进程通信和返回顺序影响。</p>
      </template>

      <template v-else-if="id==='storage'">
        <h2>先用完哪种资源？</h2>
        <p>每节点每秒需要 512 个样本，每个 256 KiB。每次顺序读取一整组，所有样本都被使用。</p>
        <div class="capacity" v-for="item in needs" :key="item.label">
          <div class="between"><b>{{item.label}}</b><strong :class="{warn:item.need>item.cap}">{{item.need>item.cap?'超出':'占用'}} {{fmt(100*(item.need>item.cap?item.need-item.cap:item.need)/item.cap)}}%</strong></div>
          <div class="meter"><i :style="{width:pct(Math.min(item.cap,item.need),item.cap)}"></i></div>
          <div class="between"><span>需要 {{fmt(item.need)}} {{item.unit}}</span><span>上限 {{fmt(item.cap)}} {{item.unit}}</span></div>
        </div>
        <div class="note">
          <b>供给上限取两者较小值 · {{store.bottleneck}}</b>
          按带宽能供应 {{fmt(store.byteRate)}} 样本/秒，按请求数能供应 {{fmt(store.requestRate)}} 样本/秒。按目标速度最多支撑 {{store.fullNodes}} 个节点。
        </div>
        <h3>改变打包大小</h3>
        <div class="choices storage">
          <button v-for="n in [1,4,16,64,256]" :key="n" :aria-pressed="s.pack===n" @click="s.pack=n">
            <span>{{n}} 个/次</span><span class="meter"><i :style="{width:pct(storagePlan({...s,pack:n}).limit,store.byteRate)}"></i></span>
            <b>{{fmt(storagePlan({...s,pack:n}).limit)}} 样本/s</b>
          </button>
        </div>
        <p>上限未计入元数据、重试、额外读取或缓存命中。随机访问只用到组内部分样本时，请按实际读取字节数重新估算。</p>
      </template>

      <template v-else>
        <h2>哪一批让主进程等得最久？</h2>
        <p>色柱表示取下一批的等待时间，四种配置共用同一纵轴。第 9、21、33 批各注入一次额外 20 ms 的读取等待。</p>
        <div class="between"><span>本轮最高 {{ms(maxWait)}}</span><button class="text-link" @click="s.step=active.peak.step">定位本组峰值</button></div>
        <div class="bars">
          <button v-for="r in active.rows" :key="r.step" :aria-pressed="s.step===r.step" @click="s.step=r.step" :aria-label="'第 '+r.step+' 批等待 '+ms(r.wait)" :title="r.step+' · '+ms(r.wait)">
            <i :style="{height:pct(r.wait,maxWait)}"></i>
          </button>
        </div>
        <div class="between"><span>第 1 批</span><span>12</span><span>24</span><span>36</span></div>
        <div class="note">
          <b>第 {{s.step}} 批 · 样本 {{batch.first}} – {{batch.first+batch.samples-1}}</b>
          等待 {{ms(batch.wait)}}，消费 {{ms(batch.consumer)}}，共 {{ms(batch.total)}}。
        </div>
        <h3>第 {{s.trial}} 次实验 · 每组 {{active.samples}} 个计时样本</h3>
        <div class="choices traces">
          <button v-for="(r,i) in runs" :key="i" :aria-pressed="s.config===i" @click="s.config=i">
            <span>{{label(configs[i])}}</span><span>{{fmt(r.share)}}% 等待</span><b>{{fmt(r.rate)}} 样本/s</b>
          </button>
        </div>
        <p>本组预热 {{ms(active.warmup)}}，未计入上方总耗时。数据来自 PyTorch {{trace.torch}} 的本机实测。每个样本另等 2 ms，消费每批时等待 6 ms 代替模型计算。CSV 以纳秒保留原始时长。</p>
      </template>
    </div>
  </section>
</template>
<style scoped>
.data-lab {
  display:grid; grid-template-columns:minmax(264px,1fr) minmax(0,2.12fr); gap:22px; align-items:start;
  color:var(--body); font-size:14px; font-variant-numeric:tabular-nums;
  --blue:#3d62b3; --orange:#af4919; --sand:#ffe0bf; --bar:#078263
}
.dark .data-lab { --orange:#ffb77c; --sand:#724125; --blue:#547ccd; --bar:#138068 }
.panel { border-radius:16px; border:1px solid var(--border); padding:clamp(16px,2vw,26px); min-width:0 }
h2,h3,b { color:var(--ink) }
h2 { font-size:19px }
h3 { font-size:15px; margin:20px 0 12px }
p { margin:13px 0; line-height:1.8 }
p:last-child { margin-bottom:0 }
label { display:block; font-weight:500; margin:20px 0 }
label b { float:right }
input,select { accent-color:var(--accent) }
input[type=range],select { width:100%; display:block; margin:9px 0 0 }
select { padding:9px 8px; border-radius:8px; font-size:15px; color:var(--ink); background:var(--wash); border:1px solid var(--border) }
.toggle,.between,.rank,.pack,.timeline,.axis { display:flex; align-items:center; gap:8px }
.toggle input { width:16px; height:16px }
.between,.axis { justify-content:space-between; flex-wrap:wrap; font-size:13px }
.note { padding:14px; background:var(--wash); border-radius:10px; margin:18px 0; line-height:1.8 }
.note b { color:var(--accent) }
div.note b { display:block; margin-bottom:4px }
.data-stats { display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:8px; margin-bottom:22px }
.data-stats div { background:var(--tint); padding:12px; border-radius:10px; font-size:13px }
.data-stats strong { display:block; font-size:clamp(16px,1.32vw,19px); color:var(--accent); margin-top:4px; line-height:1.45; overflow-wrap:anywhere }
.rank { flex-wrap:wrap; padding:12px 0; border-top:1px solid var(--border) }
.rank b { width:56px }
.pack { border:1px solid var(--border); border-radius:8px; padding:4px; gap:4px }
.pack span { display:grid; place-items:center; width:30px; height:30px; border-radius:6px; background:var(--tint); color:var(--accent); font-weight:600 }
.pack .pad { border:1px dashed var(--orange); color:var(--orange); background:var(--wash) }
.pack .skip { text-decoration:line-through; color:var(--muted); background:var(--wash) }
.timeline { margin:10px 0 }
.axis { padding-left:42px }
.timeline b { flex:0 0 34px }
.track { position:relative; height:48px; flex:1; background:var(--wash); border-radius:5px }
.track.train { background:var(--sand) }
.track button { position:absolute; height:100%; background:var(--blue); color:white; font-size:11px; border-radius:4px; border:1px solid var(--paper); overflow:hidden; container-type:inline-size }
.track.train button { background:var(--bar) }
.track button[aria-pressed=true] { outline:2px solid var(--ink); z-index:1; outline-offset:1px }
@container (width < 16px) { .track button span { display:none } }
.depths { display:grid; grid-template-columns:repeat(6,minmax(0,1fr)); gap:6px }
.depths button { background:var(--wash); font-size:13px; padding:10px 0; border-radius:8px }
.depths b { display:block; margin-top:4px }
.depths [aria-pressed=true],.choices [aria-pressed=true] { background:var(--tint); color:var(--accent); box-shadow:inset 0 0 0 1px var(--accent) }
.depths button:hover,.choices button:hover { color:var(--accent); text-decoration:underline }
.capacity { margin:20px 0 }
.capacity strong { color:var(--accent) }
.capacity .warn { color:var(--orange) }
.meter { display:block; width:100%; background:var(--border); margin:9px 0; border-radius:6px; overflow:hidden; height:9px }
.meter i,.bars i { display:block; background:var(--accent); height:100%; min-width:2px }
.capacity:has(.warn) i { background:var(--orange) }
.choices { display:grid; gap:4px }
.choices button { border-radius:8px; font-size:13px; text-align:right; display:grid; align-items:center; padding:10px; grid-template-columns:1fr 2fr 1.25fr; gap:6px; background:var(--wash) }
.choices button span:first-child { text-align:left }
.traces button { grid-template-columns:1.8fr 1fr 1fr }
.bars { display:flex; gap:2px; margin:12px 0 4px; height:164px; background:repeating-linear-gradient(0deg,var(--border) 0 1px, transparent 1px 25%) }
.bars button { flex:1; display:flex; align-items:flex-end; min-width:0 }
.bars i { border-radius:4px 4px 0 0; width:100%; min-height:2px }
.bars button[aria-pressed=true],.bars button:hover { background:var(--sand) }
.bars button[aria-pressed=true] i,.bars button:hover i { background:var(--orange) }
@media(max-width:940px) {
  .depths { grid-template-columns:repeat(3,minmax(0,1fr)) }
  .traces button { grid-template-columns:1fr 1fr }
  .traces button span:first-child { grid-column:1/-1; font-weight:600 }
  .traces button span:nth-child(2) { text-align:left }
}
@media(max-width:810px) { .data-lab { grid-template-columns:minmax(0,1fr); gap:16px } }
@media(max-width:560px) {
  .rank b { width:100% }
  .rank { gap:6px }
  .pack span { width:25px; height:27px }
  .storage button { grid-template-columns:65px 1fr 98px; padding:10px 6px; font-size:12px }
  .data-stats { gap:5px }
  .data-stats div { padding:10px 6px; font-size:12px }
  .data-stats strong { font-size:14px }
  .bars { gap:1px }
  .track button { border-width:0 .5px }
  .between,.axis { font-size:12px }
}
@media(max-width:380px) { .data-stats strong { font-size:12px } }
</style>
