<script setup>
import { computed, ref } from 'vue'
import { RotateCcw } from '@lucide/vue'
import { burst, contextCost, dispatch, transfer } from '../scaling.mjs'

const { id } = defineProps({id:{type:String,required:true}})
const defaults = {
  routing: { pattern:'skew', factor:1, dropless:true, selected:4 },
  window: { length:8192, width:1024, global:8, position:100 },
  handoff: { length:8192, bandwidth:25, fixed:2, saving:60, reuse:0, gap:8 }
}
const task = {
  routing:'选中 T4，切到「按容量截断」。再把容量系数调到 1.5，观察 E0 的变化。',
  window:'保持序列长度不变，把全局层数从 8 降到 0。最后一个位置能直接看到开头吗？',
  handoff:'把带宽降到 10 GiB/s。若解码端已经有一半前缀，迁移还会拖慢请求吗？'
}
const state = ref({...defaults[id]})
function reset() { state.value = {...defaults[id]} }
const lengths = [1024,2048,4096,8192,16384,32768,65536,131072]
const fmt = x=>x.toLocaleString('en-US',{maximumFractionDigits:3})
const pct = x=>Number((100*x).toFixed(2))+'%'
const ms = x=>Number(x.toFixed(2))+' ms'
const moe = computed(()=>{
  const {pattern,factor,dropless} = state.value
  return dispatch(pattern,factor,dropless)
})
const context = computed(()=>{
  const {length,width,global,position} = state.value
  const cost = contextCost(length,width,global)
  const end = Math.round((length-1)*position/100)
  const first = Math.max(0,end-cost.window+1)
  return { ...cost, end, first, fraction:cost.window/length }
})
const forecast = computed(()=>{
  const {length,bandwidth,fixed,saving,reuse} = state.value
  const run = rate => transfer(length,rate,fixed,saving,reuse/100)
  const comparisons = [...new Set([5,10,25,50,100,bandwidth])].sort((a,b)=>a-b)
    .map(rate=>({rate,...run(rate)}))
  const single = run(bandwidth)
  return { ...single, comparisons, max:Math.max(1,saving,comparisons[0].cost),
           rows:burst(single.cost,saving,state.value.gap) }
})
const metrics = computed(()=>{
  if (id==='routing') return [['跨卡副本',moe.value.remote+' 份'],['往返载荷',moe.value.roundTripKiB+' KiB'],['截断副本',moe.value.dropped+' 份']]
  if (id==='window') return [['KV 缓存',fmt(context.value.mib)+' MiB'],['缓存节省',pct(1-context.value.mib/context.value.fullMiB)],['配对占比',pct(context.value.pairRatio)]]
  const {gib,cost,net} = forecast.value
  return [['迁移数据',fmt(gib*1024)+' MiB'],['迁移耗时',ms(cost)],[net<0?'净增加':'净节省',ms(Math.abs(net))]]
})
</script>

<template>
  <section class="scaling" aria-label="分布式推理与缓存实验">
    <div class="controls">
      <div class="split"><h2>实验参数</h2><button class="text-link" @click="reset"><RotateCcw :size="15"/>重置</button></div>
      <template v-if="id==='routing'">
        <label>路由分布<select v-model="state.pattern">
          <option value="skew">偏斜 · E0 热点</option><option value="even">均衡 · 混合分发</option><option value="local">均衡 · 全部本地</option>
        </select></label>
        <label>溢出策略<select v-model="state.dropless">
          <option :value="true">保留全部副本</option><option :value="false">按容量截断</option>
        </select></label>
        <label>容量系数<b>{{state.factor}}</b><input type="range" min=".5" max="2" step=".25" v-model.number="state.factor"></label>
        <p>每个专家的参考容量为 {{moe.capacity}} 份。{{state.dropless?'当前允许超额计算。':'只保留最先到达的副本。'}}</p>
      </template>
      <template v-else>
        <label>序列长度<select v-model.number="state.length"><option v-for="n in lengths" :key="n" :value="n">{{fmt(n)}} Token</option></select></label>
        <template v-if="id==='window'">
          <label>窗口宽度<select v-model.number="state.width"><option v-for="n in [256,512,...lengths]" :value="n" :key="n">{{fmt(n)}} Token</option></select></label>
          <label>全局层数<b>{{state.global}} / 32</b><input type="range" min="0" max="32" v-model.number="state.global"></label>
          <label>查看查询位置<b>{{fmt(context.end)}}</b><input type="range" min="0" max="100" v-model.number="state.position"></label>
        </template>
        <template v-else>
          <label>有效带宽<b>{{state.bandwidth}} GiB/s</b><input type="range" min="1" max="100" v-model.number="state.bandwidth"></label>
          <label>可复用前缀<b>{{state.reuse}}%</b><input type="range" min="0" max="100" step="25" v-model.number="state.reuse"></label>
          <label>固定开销<b>{{state.fixed}} ms</b><input type="range" min="0" max="20" v-model.number="state.fixed"></label>
          <label>其他环节节省<b>{{state.saving}} ms</b><input type="range" min="0" max="200" v-model.number="state.saving"></label>
        </template>
      </template>
      <p class="exercise"><strong>动手试试</strong>{{task[id]}}</p>
    </div>
    <div class="scale-output">
      <div class="metrics" aria-live="polite">
        <div v-for="[label,value] in metrics" :key="label">{{label}}<strong>{{value}}</strong></div>
      </div>
      <template v-if="id==='routing'">
        <h2>从 Token 到专家</h2>
        <p>点击 Token 追踪两条路径。T0–T3 来自卡 0，T4–T7 来自卡 1。</p>
        <div class="token-set">
          <button v-for="(_,i) in moe.tokens" :key="i" :aria-pressed="i===state.selected" @click="state.selected=i">T{{i}}</button>
        </div>
        <div class="routes">
          <div v-for="r in moe.tokens[state.selected]" :key="r.expert">
            <b>卡 {{r.from}} → 卡 {{r.to}}</b>
            <span>E{{r.expert}} · {{pct(r.weight)}} · {{r.dropped?'已截断':r.from===r.to?'本地':'跨卡'}}</span>
          </div>
        </div>
        <h3>各专家的路由分配</h3>
        <div class="queue" v-for="(queue,i) in moe.experts" :key="i">
          <b>E{{i}}</b>
          <span v-for="j in 8" :key="j" :class="{over:j>moe.capacity,used:queue[j-1],remote:queue[j-1]?.from!==queue[j-1]?.to,dropped:queue[j-1]?.dropped,chosen:queue[j-1]?.t===state.selected}">
            {{queue[j-1]?'T'+queue[j-1].t:''}}
          </span>
        </div>
        <p class="legend"><span>本地</span><span>跨卡</span>虚线表示超额，删除线表示截断。</p>
        <p class="summary">卡 0 向卡 1 发送 {{moe.traffic[0][1]}} 份，反向 {{moe.traffic[1][0]}} 份。每份含 4,096 个 BF16 数值，回传大小相同。合计 {{moe.remote}} × 8 KiB × 2 = {{moe.roundTripKiB}} KiB。</p>
        <p>专家 E0、E1 在卡 0，E2、E3 在卡 1。按 Token 序号分配，截断发生在发送前。显示原始门控权重，不模拟重路由、填充和通信协议开销。</p>
      </template>
      <template v-else-if="id==='window'">
        <h2>一个查询能直接看到哪些位置？</h2>
        <p>位置从 0 开始编号。横轴为键，纵轴为查询。蓝线标出选中行的可见范围。</p>
        <div class="masks">
          <div v-for="(n,i) in [state.global,32-state.global]" :key="i">
            <b>{{i?'窗口':'全局'}} · {{n}} 层</b>
            <svg viewBox="0 0 200 136" role="img" :aria-label="i?'窗口因果掩码':'完整因果掩码'">
              <path :d="i?'M0 0 L200 136 H'+(200-200*context.fraction)+' L0 '+136*context.fraction+'Z':'M0 0 L200 136 H0Z'" fill="var(--accent)" opacity=".34"/>
              <path v-for="k in 7" :key="k" :d="'M'+25*k+' 0v136 M0 '+17*k+'h200'" stroke="var(--paper)" stroke-width=".65"/>
              <line :x1="i?200*context.first/state.length:0" :x2="200*(1+context.end)/state.length" :y1="1+134*state.position/100" :y2="1+134*state.position/100" stroke="var(--blue)" stroke-width="4" stroke-linecap="round"/>
            </svg>
            <strong>{{i?fmt(context.first):0}} – {{fmt(context.end)}}</strong>
            <small>每层每头共 {{fmt(i?context.local:context.full)}} 对</small>
          </div>
        </div>
        <h3>单条序列的 KV 缓存</h3>
        <div class="split">全部全局层<b>{{fmt(context.fullMiB)}} MiB</b></div><div class="meter"><i style="width:100%"/></div>
        <div class="split">当前设计<b>{{fmt(context.mib)}} MiB</b></div>
        <div class="meter"><i :style="{width:pct(state.global/32)}"/><i class="local" :style="{width:pct((32-state.global)/32*context.fraction)}"/></div>
        <p class="legend"><span>全局层</span><span>窗口层</span></p>
        <p class="summary">{{state.global}} 层保留 {{fmt(state.length)}} 个位置，{{32-state.global}} 层各保留 {{fmt(context.window)}} 个位置。对每个查询头，跨层合计 {{fmt(context.pairs)}} 对，只占全局方案的 {{pct(context.pairRatio)}}。</p>
        <p>窗口含当前位置，图为连续近似，计数使用精确整数。每层有 8 个 KV 头，头维 128，BF16。假设窗口外的 KV 能及时回收。未计分页、临时副本与多层间接依赖，配对占比不等于耗时占比。</p>
      </template>
      <template v-else>
        <h2>在什么带宽下值得迁移？</h2>
        <p>点击一行切换带宽。条长为迁移总耗时，短于竖线才有净收益。</p>
        <div class="legend"><span>数据传输</span><span>固定开销</span>竖线为 {{state.saving}} ms</div>
        <button v-for="row in forecast.comparisons" :key="row.rate" class="comparison" :aria-pressed="row.rate===state.bandwidth" @click="state.bandwidth=row.rate">
          <span>{{row.rate}} GiB/s</span>
          <span class="meter"><i :style="{width:pct(row.wireMs/forecast.max)}"/><i class="local" :style="{width:pct(state.fixed/forecast.max)}"/><em :style="{left:pct(state.saving/forecast.max)}"/></span>
          <b>{{ms(row.cost)}}</b>
        </button>
        <p class="summary">需搬运 {{fmt(forecast.missing)}} 个位置。传输 {{ms(forecast.wireMs)}} 加固定开销 {{ms(state.fixed)}}，共 {{ms(forecast.cost)}}。
          <template v-if="state.saving<=state.fixed">仅固定开销就抵消了全部收益。</template>
          <template v-else-if="!forecast.missing">前缀全部命中，仍需支付固定开销。</template>
          <template v-else>盈亏平衡带宽约为 {{fmt(forecast.threshold)}} GiB/s。</template>
        </p>
        <h3>三条请求共用一条传输通道</h3>
        <label>就绪时间间隔<b>{{state.gap}} ms</b><input type="range" min="0" max="100" v-model.number="state.gap"></label>
        <table>
          <thead><tr><th>请求</th><th>就绪</th><th>排队</th><th>结束</th><th>净节省</th></tr></thead>
          <tbody><tr v-for="(row,i) in forecast.rows" :key="i">
            <th scope="row">{{'ABC'[i]}}</th>
            <td v-for="k in ['ready','wait','end','net']" :key="k">{{Number(row[k].toFixed(2))}}</td>
          </tr></tbody>
        </table>
        <p>表中单位为 ms，负数表示变慢。上方指标按单请求计算，表中另扣除串行迁移的排队时间。试着拖动间隔，直到三条请求都无需等待。</p>
        <p>每个位置含 32 层、8 个 KV 头、128 维 BF16 的 K 和 V，共 128 KiB。假设复用部分完全兼容，迁移与计算不重叠。未计布局转换和其他链路争用。</p>
      </template>
    </div>
  </section>
</template>
<style scoped>
.scaling { --blue:#486ccf; --ice:#e9efff; display:grid; grid-template-columns:minmax(260px,1fr) minmax(0,2.1fr); gap:22px; align-items:start; font-size:14px; font-variant-numeric:tabular-nums; color:var(--body) }
.dark .scaling { --blue:#91aeff; --ice:#1b2d48 }
.controls,.scale-output { padding:clamp(16px,2vw,26px); border-radius:16px; border:1px solid var(--border); min-width:0 }
.split,.legend { display:flex; align-items:center; justify-content:space-between; gap:6px; flex-wrap:wrap }
h2,h3,b { color:var(--ink) }
h2 { font-size:19px }
h3 { font-size:16px; margin:22px 0 12px }
label { display:block; margin-top:20px; font-weight:500 }
label b { float:right }
input,select { display:block; margin:8px 0 0; width:100%; accent-color:var(--accent) }
select { border:1px solid var(--border); border-radius:8px; padding:9px; font-size:15px; color:var(--ink); background:var(--wash) }
p,.legend { font-size:13px; line-height:1.8; margin:10px 0 14px }
p:last-child { margin-bottom:0 }
.exercise,.summary { margin-top:20px; border-radius:10px; padding:12px 15px; background:var(--wash) }
.exercise strong { display:block; color:var(--accent); margin-bottom:4px }
.metrics,.routes,.token-set,.masks { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:10px }
.metrics { grid-template-columns:repeat(3,minmax(0,1fr)); margin-bottom:25px; font-size:13px }
.metrics div,.routes div { border-radius:10px; padding:12px; background:var(--tint) }
.metrics strong { display:block; margin-top:3px; font-size:clamp(18px,1.6vw,22px); line-height:1.3; color:var(--accent); overflow-wrap:anywhere }
.token-set { grid-template-columns:repeat(8,minmax(0,1fr)); gap:6px }
.token-set button { border-radius:8px; padding:7px 0; background:var(--wash); border:1px solid var(--border) }
.token-set button[aria-pressed=true] { color:white; background:var(--solid); border-color:var(--solid) }
.routes div { background:var(--wash); margin-top:12px; text-align:center }
.routes span { display:block; font-size:13px; margin-top:4px }
.queue { display:grid; grid-template-columns:repeat(9,minmax(0,1fr)); align-items:center; gap:5px; margin:6px 0; font-size:13px }
.queue span { display:grid; place-items:center; height:32px; font-weight:600; border:1px solid var(--border); border-radius:6px }
.queue span.over { border-style:dashed; border-color:var(--muted) }
.queue .used { background:var(--tint); color:var(--accent) }
.queue .remote { background:var(--ice); color:var(--blue) }
.queue .chosen { outline:2px solid currentColor; outline-offset:-2px }
.queue .dropped { text-decoration:line-through 2px; color:#c1502b; background:var(--wash) }
.dark .queue .dropped { color:#ffa787 }
.legend { justify-content:flex-start; gap:4px 14px; font-size:12px }
.legend span { display:inline-flex; align-items:center; gap:6px }
.legend span::before { content:''; background:var(--accent); width:9px; height:9px; border-radius:3px }
.legend span+span::before,.meter i.local { background:var(--blue) }
.masks { gap:18px; text-align:center }
.masks svg { width:100%; background:var(--wash); border-radius:6px; margin:10px 0 }
.masks strong { display:block; color:var(--blue) }
.masks small { display:block; color:var(--muted); margin-top:4px }
.meter { position:relative; display:flex; height:12px; background:var(--wash); margin:6px 0 12px; border-radius:4px }
.meter i { background:var(--accent) }
.meter em { height:24px; width:2px; background:var(--ink); position:absolute; top:-4px }
.comparison { display:grid; grid-template-columns:80px minmax(0,1fr) 98px; align-items:center; gap:10px; width:100%; border-radius:9px; padding:13px 10px; text-align:left; font-size:13px }
.comparison b { text-align:right }
.comparison .meter { margin:0; height:16px; background:var(--border) }
.comparison:hover,.token-set button:hover { background:var(--tint) }
.comparison[aria-pressed=true] { background:var(--tint); color:var(--accent); font-weight:700 }
table { width:100%; border-collapse:collapse; margin-top:16px; table-layout:fixed; font-size:13px }
th,td { text-align:right; padding:7px 3px; border-bottom:1px solid var(--border); overflow-wrap:anywhere }
th:first-child { text-align:left; width:13% }
td:last-child { color:var(--ink); font-weight:600 }
thead { background:var(--wash) }
@media (max-width:480px) {
  table { font-size:11px }
  th,td { padding:6px 1px }
}
@media (max-width:850px) {
  .scaling { grid-template-columns:1fr; gap:16px }
  .controls { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:16px }
  .controls :is(label,p) { margin:0 }
  .controls :is(.split,p) { grid-column:1/-1 }
}
@media (max-width:590px) {
  .controls { grid-template-columns:1fr }
  .metrics,.masks,.routes { gap:6px; font-size:12px }
  .metrics div,.routes div { padding:9px 6px }
  .metrics strong { font-size:16px }
  .metrics { margin-bottom:18px }
  .token-set,.queue { gap:3px; font-size:12px }
  .comparison { font-size:12px; grid-template-columns:65px minmax(0,1fr) 78px; gap:5px; padding:11px 4px }
  .routes span { font-size:12px }
}
@media (max-width:380px) {
  .metrics strong { font-size:14px }
  .scale-output { padding:12px }
  .token-set { grid-template-columns:repeat(4,minmax(0,1fr)) }
}
</style>
