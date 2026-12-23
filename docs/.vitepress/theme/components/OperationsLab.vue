<script setup>
import { ref, computed } from 'vue'
import { RotateCcw, Download, ChevronLeft, ChevronRight } from '@lucide/vue'
import { place, serviceLevel, samples, limits, replay, compare, csv } from '../operations.mjs'

const {id} = defineProps({id:{type:String,required:true}})
const config = {
  placement: { a:1, b:1, copies:1 },
  slo: { bound:1, target:95, failures:4 },
  elasticity: { initial:2, warmup:2, peak:210, slot:5 },
  'unit-cost': { delay:0, price:3, target:95, selected:0 }
}
const challenge = {
  placement:'保持空闲总数为 2，对比两卡分散和两卡同机。为什么只有一个布局可用？',
  slo:'把失败数降到 0。成功样本的 p95 与全量达标率，哪一个发生了变化？',
  elasticity:'在第 5 桶和第 6 桶之间切换。第 3 桶末申请的副本何时开始接单？',
  'unit-cost':'将真实高峰推迟 60 秒，但保持预热时刻不变。哪套方案能同时达到按时率目标并清空队列？'
}
const s = ref({...config[id]})
const reset = ()=>{ s.value = {...config[id]} }
const fmt = n=>n.toLocaleString('en-US')
const pct = n=>Number((n*100).toFixed(2))+'%'
const money = n=>'¥'+n.toFixed(2)
const layout = computed(()=>place(s.value.a,s.value.b,s.value.copies))
const slo = computed(()=>serviceLevel(s.value.bound,s.value.target,s.value.failures))
const flow = computed(()=>replay(s.value.initial,0,s.value.warmup,s.value.peak))
const current = computed(()=>flow.value.rows[s.value.slot-1])
const comparison = computed(()=>compare(s.value.delay,s.value.price,s.value.target))
const selected = computed(()=>comparison.value.plans.find(p=>p.id===s.value.selected))
const metrics = computed(()=>{
  if(id==='placement')return [['空闲 GPU',s.value.a+s.value.b],['可容纳副本',layout.value.capacity],['仍在等待',layout.value.pending]]
  if(id==='slo')return [['达标请求',slo.value.good+' / '+slo.value.requests],['全量达标率',pct(slo.value.ratio)],['成功 p95',slo.value.p95.toFixed(3)+' 秒']]
  if(id==='elasticity')return [['本桶就绪',current.value.ready+' 个'],['桶末积压',current.value.queue+' 条'],['积压峰值',flow.value.peakQueue+' 条']]
  return [['建议方案',comparison.value.best.label],['五分钟费用',money(comparison.value.best.bill)],['按时完成',pct(comparison.value.best.ratio)]]
})
function download() {
  const file = new Blob([csv(comparison.value.plans)],{type:'text/csv;charset=utf-8'})
  const link=document.createElement('a')
  link.href=URL.createObjectURL(file)
  link.download='replay-'+s.value.delay*30+'s-'+s.value.price+'CNY.csv'
  link.click()
  setTimeout(()=>URL.revokeObjectURL(link.href),1000)
}
</script>

<template>
  <section class="ops" aria-label="生产实践实验">
    <div class="panel">
      <div class="line"><h2>实验参数</h2><button class="text-link" @click="reset"><RotateCcw :size="15"/>重置</button></div>
      <template v-if="id==='placement'">
        <label v-for="key in ['a','b']" :key="key">节点 {{key.toUpperCase()}} 空闲 GPU<b>{{s[key]}} / 4</b>
          <input type="range" min="0" max="4" v-model.number="s[key]">
        </label>
        <label>新增双卡副本<b>{{s.copies}} 个</b><input type="range" min="1" max="4" v-model.number="s.copies"></label>
        <div class="choices">
          <button v-for="([a,b,name]) in [[1,1,'两卡分散'],[2,0,'两卡同机'],[2,2,'每机空两卡']]" :key="name" :aria-pressed="s.a===a&&s.b===b" @click="s.a=a;s.b=b">{{name}}</button>
        </div>
      </template>
      <template v-else-if="id==='slo'">
        <label>首字时限<select v-model.number="s.bound"><option v-for="n in limits.slice(0,4)" :key="n" :value="n">{{n}} 秒</option></select></label>
        <label>服务目标<b>{{s.target}}%</b><input type="range" min="80" max="99" v-model.number="s.target"></label>
        <label>失败或超时<b>{{s.failures}} 条</b><input type="range" min="0" max="24" v-model.number="s.failures"></label>
        <p>固定 96 条成功样本。调整失败数时，原始请求总数随之改变。</p>
      </template>
      <template v-else-if="id==='elasticity'">
        <label>初始就绪副本<b>{{s.initial}} 个</b><input type="range" min="2" max="4" v-model.number="s.initial"></label>
        <label>启动时间<b>{{30*s.warmup}} 秒</b><input type="range" min="1" max="4" v-model.number="s.warmup"></label>
        <label>高峰每桶请求<b>{{s.peak}} 条</b><input type="range" min="90" max="300" step="30" v-model.number="s.peak"></label>
        <p>每桶 30 秒，平时到达 90 条，第 3–5 桶为高峰。每个就绪副本每桶能处理 60 条。</p>
      </template>
      <template v-else>
        <label>高峰延后<select v-model.number="s.delay"><option :value="0">准时开场</option><option :value="1">延后 30 秒</option><option :value="2">延后 60 秒</option></select></label>
        <label>每 GPU 小时单价<b>{{s.price}} 元</b><input type="range" min="1" max="20" v-model.number="s.price"></label>
        <label>按时率目标<b>{{s.target}}%</b><input type="range" min="50" max="100" v-model.number="s.target"></label>
        <button class="text-link export" @click="download"><Download :size="16"/>导出逐桶 CSV</button>
      </template>
      <p class="tip"><strong>动手试试</strong>{{challenge[id]}}</p>
    </div>
    <div class="panel output-panel">
      <div class="summary-ops" aria-live="polite"><div v-for="[name,value] in metrics" :key="name">{{name}}<strong>{{value}}</strong></div></div>
      <template v-if="id==='placement'">
        <h2>两台机器的分配结果</h2>
        <p>每个新副本占同一节点上的两张完整 GPU。先尝试节点 A，再尝试节点 B。</p>
        <div class="node" v-for="(node,i) in layout.nodes" :key="i">
          <div class="line"><b>节点 {{i?'B':'A'}}</b><span>新增 {{node.assigned}} 个 · 余 {{node.idle}} 张</span></div>
          <div class="chips">
            <div v-for="k in 4" :key="k" :class="k<=node.used?'used':k<=node.used+node.assigned*2?'fresh':'idle'">
              <small>GPU {{k-1}}</small>
              <strong>{{k<=node.used?'已占用':k<=node.used+node.assigned*2?'Pod '+((i?layout.nodes[0].assigned:0)+Math.ceil((k-node.used)/2)):'空闲'}}</strong>
            </div>
          </div>
        </div>
        <p class="detail">各节点可容纳的新增副本数分别为 {{Math.floor(s.a/2)}} 和 {{Math.floor(s.b/2)}}。
          <template v-if="!layout.pending">全部 {{s.copies}} 个新副本都有位置。</template>
          <template v-else>可放入 {{layout.placed}} 个，还有 {{layout.pending}} 个 Pending。{{layout.nodes[0].idle+layout.nodes[1].idle===2?'每台各剩一张，不能拼成同一个双卡 Pod。':'剩余卡数不足以再运行一个双卡 Pod。'}}</template>
        </p>
        <p>仅检查整数 GPU 容量。编号用于示意，调度器选择节点，具体设备还要由节点侧分配。未模拟亲和性、污点、拓扑及 CPU 等其他约束。</p>
      </template>
      <template v-else-if="id==='slo'">
        <h2>成功请求的首字延迟</h2>
        <p>条长表示该区间的请求数，每行右侧是两个副本合计的累计数量。</p>
        <div class="keys"><span>副本 A</span><span>副本 B</span>✓ 表示在时限内</div>
        <div class="histogram" v-for="(label,i) in ['≤ 0.25 秒','(0.25, 0.5]','(0.5, 1]','(1, 2]','> 2 秒']" :key="i">
          <span>{{label}}</span>
          <div class="track"><span v-for="(counts,j) in samples" :key="j" :style="{width:pct(counts[i]/30)}">{{counts[i]||''}}</span></div>
          <b>{{slo.cumulative[i]}}</b><strong>{{limits[i]<=s.bound?'✓':''}}</strong>
        </div>
        <div class="line budget"><b>错误预算</b><strong>{{slo.remaining<0?'已超出 '+(-slo.remaining):'剩余 '+slo.remaining}} 条</strong></div>
        <p class="detail">按 {{s.target}}% 目标，最多允许 {{slo.budget}} 条未达标。实际有 {{slo.total-slo.good}} 条成功但首字过慢，另有 {{s.failures}} 条失败。只看成功请求会得到 {{pct(slo.good/slo.total)}} 的达标率。</p>
        <p>区间单位为秒，右端点计入本行。成功样本 p95 根据经典直方图在 1 至 2 秒间线性插值。失败请求不进入直方图，但计入全量达标率。</p>
      </template>
      <template v-else-if="id==='elasticity'">
        <div class="line"><h2>第 {{s.slot}} 桶 · {{(s.slot-1)*30}}–{{s.slot*30}} 秒</h2>
          <div class="step"><button :disabled="s.slot===1" @click="s.slot--" aria-label="上一桶"><ChevronLeft :size="19"/></button><button :disabled="s.slot===10" @click="s.slot++" aria-label="下一桶"><ChevronRight :size="19"/></button></div>
        </div>
        <div class="keys"><span>本桶到达</span><span>桶末积压</span>点击柱组查看明细</div>
        <div class="chart">
          <button v-for="r in flow.rows" :key="r.slot" :aria-pressed="s.slot===r.slot" @click="s.slot=r.slot" :aria-label="'第 '+r.slot+' 桶，到达 '+r.arrivals+'，积压 '+r.queue">
            <span><i v-for="k in ['arrivals','queue']" :key="k" :style="{height:pct(r[k]/Math.max(s.peak,flow.peakQueue))}"/></span>
            {{r.slot}}
          </button>
        </div>
        <div class="data-line"><span>就绪 {{current.ready}}</span><span>桶初启动中 {{current.starting}}</span><span>处理上限 {{current.capacity}}</span></div>
        <p class="detail">上桶积压 {{current.queue+current.served-current.arrivals}} 条，加新到 {{current.arrivals}} 条，完成 {{current.served}} 条，余 {{current.queue}} 条。{{current.launch?'桶末再申请 1 个副本，第 '+(s.slot+s.warmup+1)+' 桶开始可用。':current.queue?'已达到四个副本上限，需等待队列消化。':'没有积压，无需新增副本。'}}</p>
        <p>五分钟内到达 {{fmt(flow.total)}} 条，结束时还有 {{flow.left}} 条。按先到先服务处理，桶末有积压时最多新增一个副本。教学规则不缩容，未模拟真实 HPA 的采样与稳定窗口。</p>
      </template>
      <template v-else>
        <h2>相同流量下的四种策略</h2>
        <p>点击一行查看成本。需先满足按时率目标且末尾无积压，再按五分钟费用从低到高选择。</p>
        <div class="plan"><span>策略</span><span>按时率</span><span>费用</span><span>积压</span></div>
        <button class="plan" v-for="p in comparison.plans" :key="p.id" @click="s.selected=p.id" :aria-pressed="s.selected===p.id">
          <b>{{p.label}}</b><span>{{pct(p.ratio)}}</span><span>{{money(p.bill)}}</span><span>{{p.left}}</span>
        </button>
        <div class="line budget"><b>{{selected.label}}</b><strong>每千次按时 ¥{{selected.unit.toFixed(3)}}</strong></div>
        <p class="detail">按时 {{fmt(selected.good)}} / {{fmt(selected.total)}} 条，按时率{{selected.good*100>=s.target*selected.total?'达标':'未达标'}}。{{selected.left?'结束时仍有 '+selected.left+' 条积压，不能入选。':'结束时队列已清空。'}}共计 {{selected.slots}} 个副本桶 × 2 张 GPU × 30 秒，按 {{s.price}} 元每 GPU 小时分摊，合计 {{money(selected.bill)}}。</p>
        <p>第 {{3+s.delay}}–{{5+s.delay}} 桶为实际高峰。计划方案在第 1 桶开始预热两个额外副本，第 3–5 桶接单。其余方案按第 58 课规则运行，启动需 60 秒且计费。到达桶内完成才算按时。</p>
        <p>单价为教学假设，未计五分钟之外的成本。CSV 的策略编号 0 表示按计划预热，2、3、4 表示初始就绪副本数。</p>
      </template>
    </div>
  </section>
</template>
<style scoped>
.ops { --blue:#496ac7; display:grid; grid-template-columns:minmax(260px,1fr) minmax(0,2.05fr); align-items:start; gap:22px; color:var(--body); font-size:14px; font-variant-numeric:tabular-nums }
.dark .ops { --blue:#94b0ff }
.panel { min-width:0; padding:clamp(16px,2vw,26px); border:1px solid var(--border); border-radius:16px }
.line,.choices,.step,.keys,.data-line { display:flex; align-items:center; gap:8px; flex-wrap:wrap }
.line,.data-line { justify-content:space-between }
h2 { font-size:19px; color:var(--ink) }
p,.keys { font-size:13px; line-height:1.8; margin:13px 0 }
p:last-child { margin-bottom:0 }
strong { color:var(--accent) }
label { display:block; margin:20px 0; font-weight:500 }
label b { color:var(--ink); float:right }
input,select { width:100%; display:block; margin:9px 0 0; accent-color:var(--accent) }
select { border:1px solid var(--border); border-radius:8px; padding:9px; font-size:15px; color:var(--ink); background:var(--wash) }
.tip,.detail,.node { border-radius:10px; padding:14px; background:var(--wash); margin-top:18px }
.tip strong { display:block; margin-bottom:4px }
.summary-ops,.chips,.histogram,.plan,.chart { display:grid; align-items:center; gap:8px }
.summary-ops { grid-template-columns:repeat(3,minmax(0,1fr)); align-items:stretch; margin-bottom:23px }
.summary-ops div { background:var(--tint); border-radius:10px; padding:12px 10px; font-size:13px }
.summary-ops strong { display:block; font-size:clamp(16px,1.5vw,22px); margin-top:4px; line-height:1.45; overflow-wrap:anywhere }
.choices button,.step button { padding:7px 9px; font-size:13px; border:1px solid var(--border); background:var(--paper); border-radius:8px }
button:disabled { opacity:.45; cursor:default }
.choices button[aria-pressed=true],.plan[aria-pressed=true],.chart button[aria-pressed=true] { background:var(--tint); color:var(--accent); font-weight:700; border-color:var(--accent) }
button:hover:not(:disabled) { color:var(--accent); border-color:var(--accent) }
.node .line { font-size:13px }
.node b,.plan b { color:var(--ink) }
.chips { grid-template-columns:repeat(4,minmax(0,1fr)); margin-top:12px }
.chips div { border:1px solid var(--border); text-align:center; padding:12px 0; border-radius:8px; background:var(--paper) }
.chips small { font:12px var(--mono) }
.chips strong { display:block; font-size:14px; margin-top:4px }
.chips .idle { border-style:dashed; border-color:var(--muted) }
.chips .used { background:var(--border) }
.chips .used strong { color:var(--muted) }
.chips .fresh { background:var(--tint); border-color:var(--accent) }
.keys { gap:4px 16px; color:var(--muted) }
.keys span { display:inline-flex; gap:6px; align-items:center }
.keys span::before { content:''; display:inline-block; width:10px; height:10px; border-radius:3px; background:var(--solid) }
.keys span+span::before,.track span+span,.chart i+i { background:#496ac7 }
.histogram { grid-template-columns:80px 1fr 28px 18px; margin:10px 0; font-size:13px }
.track { display:flex; height:27px; background:var(--wash); border-radius:5px; overflow:hidden }
.track span { text-align:center; font-size:12px; line-height:27px; color:white; background:var(--solid); font-weight:600 }
.histogram b { text-align:right }
.budget { border-top:1px solid var(--border); padding-top:16px; margin-top:20px }
.chart { grid-template-columns:repeat(10,minmax(0,1fr)); gap:4px; font-size:13px }
.chart button { border:1px solid transparent; border-radius:6px; padding:10px 0 6px }
.chart span { display:flex; height:154px; justify-content:center; align-items:flex-end; gap:2px; margin-bottom:6px; background:repeating-linear-gradient(0deg,var(--border) 0 1px,transparent 1px 25%) }
.chart i { background:var(--solid); width:34%; border-radius:3px 3px 0 0 }
.data-line { margin-top:18px; color:var(--ink); font-weight:600; font-size:13px }
.plan { grid-template-columns:1.4fr 1fr 1fr .65fr; gap:4px; font-size:14px; width:100%; padding:11px 10px; border-radius:8px; text-align:right; border:1px solid transparent }
.plan :first-child { text-align:left }
div.plan { color:var(--muted); font-size:13px }
@media(max-width:850px){
  .ops { grid-template-columns:1fr; gap:16px }
  .panel:first-child { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:16px }
  .panel:first-child :is(.line,.choices,p,.export) { grid-column:1/-1 }
  .panel:first-child :is(label,p) { margin:0 }
}
@media(max-width:580px){
  .panel:first-child { grid-template-columns:1fr }
  .summary-ops,.chips { gap:5px }
  .summary-ops div { font-size:12px; padding:10px 6px }
  .summary-ops strong { font-size:15px }
  .histogram { grid-template-columns:64px 1fr 21px 12px; font-size:12px; gap:5px }
  .track span { font-size:11px }
  .plan,div.plan { font-size:12px; padding:10px 4px }
  .node { padding:10px }
  .chips small { font-size:10px }
  .chips strong,.data-line { font-size:12px }
  .chart { gap:1px }
  .chart span { height:120px; gap:1px }
  .chart i { width:38% }
  .budget { font-size:13px }
  .output-panel { padding:13px }
}
@media(max-width:380px){
  .summary-ops strong { font-size:13px }
  .step { gap:4px }
  .step button { padding:5px }
  .node { padding:9px 6px }
  .plan,div.plan { font-size:11px }
  h2 { font-size:16px }
}
</style>
