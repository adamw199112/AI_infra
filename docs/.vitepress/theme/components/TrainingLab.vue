<script setup>
import { computed, ref } from 'vue'
import { RotateCcw, Download, ChevronLeft, ChevronRight } from '@lucide/vue'
import { mesh, shards, scaler, recovery, planCsv } from '../training.mjs'

const {id} = defineProps({id:{type:String,required:true}})
const defaults = {
  mesh:{tp:2,pp:2,micro:4,rank:5,axis:'TP'},
  shards:{world:4,layers:2,prefetch:true,group:0},
  scaler:{initial:512,interval:2,index:2},
  recovery:{interval:4,failure:10,state:'pending'}
}
const hints = {
  mesh:'切换 TP、DP、PP 三种通信组。Rank 5 分别与谁通信？哪个组会跨节点？',
  shards:'选择最后一组。它的临时显存为什么少了？再把全部八层合成一组，比较整段峰值。',
  scaler:'比较第 3 次和第 6 次尝试前后的缩放倍数。把增长间隔调到 4，哪些尝试会跳过？',
  recovery:'保持在第 10 步后中断，仅把第 8 步切换为已提交。能少重放几个训练步？'
}
const s = ref({...defaults[id]})
const reset = ()=>{ s.value = {...defaults[id]} }
const grid = computed(()=>mesh(s.value.tp,s.value.pp,s.value.rank,s.value.micro))
const mem = computed(()=>shards(s.value.world,s.value.layers,s.value.prefetch))
const group = computed(()=>mem.value.rows[s.value.group])
const history = computed(()=>scaler(s.value.initial,s.value.interval))
const attempt = computed(()=>history.value[s.value.index])
const plan = computed(()=>recovery(s.value.interval,s.value.failure,s.value.state))
const fmt = n=>n.toLocaleString('en-US')
const unit = n=>fmt(n)+' MiB'
const share = (n,d)=>n/d*100+'%'
const events = {keep:'保留',replay:'重放',new:'新算'}
const status = {complete:'已提交',pending:'未提交',missing:'缺少文件'}
const metrics = computed(()=>{
  if(id==='mesh')return [['数据并行',grid.value.dp+' 路'],['全局批量',grid.value.batch+' 条'],['理想气泡',Number((grid.value.bubble*100).toFixed(2))+'%']]
  if(id==='shards')return [['常驻分片',unit(mem.value.resident)],['当前合计',unit(group.value.total)],['整段峰值',unit(mem.value.peak)]]
  if(id==='scaler')return [['当前尝试','第 '+attempt.value.attempt+' 次'],['本次更新',attempt.value.skip?'跳过':'执行'],['下次倍数',fmt(attempt.value.scale)]]
  return [['恢复位置',plan.value.saved?'第 '+plan.value.saved+' 步':'初始化'],['重放步数',plan.value.replay+' 步'],['重放样本',plan.value.replay*8+' 条']]
})
function download(){
  const a=document.createElement('a')
  a.href=URL.createObjectURL(new Blob([planCsv(plan.value.rows)],{type:'text/csv;charset=utf-8'}))
  a.download=`steps-${s.value.interval}-${s.value.failure}-${s.value.state}.csv`
  a.click()
  setTimeout(()=>URL.revokeObjectURL(a.href),1000)
}
</script>

<template>
  <section class="training" aria-label="分布式训练实验">
    <div class="panel controls">
      <div class="line"><h2>实验参数</h2><button class="text-link" @click="reset"><RotateCcw :size="15"/>重置</button></div>
      <template v-if="id==='mesh'">
        <label>张量并行 TP<select v-model.number="s.tp"><option v-for="k in [1,2,4]" :key="k" :value="k">{{k}} 路</option></select></label>
        <label>流水线并行 PP<select v-model.number="s.pp"><option v-for="k in [1,2,4]" :key="k" :value="k">{{k}} 段</option></select></label>
        <label>每次更新微批数<b>{{s.micro}}</b><input type="range" v-model.number="s.micro" min="1" max="16"></label>
      </template>
      <template v-else-if="id==='shards'">
        <label>分片组进程数<select v-model.number="s.world"><option v-for="k in [2,4,8]" :key="k" :value="k">{{k}} 个</option></select></label>
        <label>每组管理层数<select v-model.number="s.layers" @change="s.group=0"><option v-for="k in [1,2,4,8]" :key="k" :value="k">{{k}} 层</option></select></label>
        <label>预取下一组<select v-model="s.prefetch"><option :value="true">开启</option><option :value="false">关闭</option></select></label>
      </template>
      <template v-else-if="id==='scaler'">
        <label>初始缩放倍数<select v-model.number="s.initial"><option v-for="k in [128,256,512,1024]" :key="k" :value="k">{{k}}</option></select></label>
        <label>增长间隔<b>{{s.interval}} 次成功</b><input type="range" min="1" max="4" v-model.number="s.interval"></label>
        <div class="steps"><button :disabled="!s.index" @click="s.index--"><ChevronLeft :size="15"/>上一次</button><button :disabled="s.index===7" @click="s.index++">下一次<ChevronRight :size="15"/></button></div>
      </template>
      <template v-else>
        <label>保存间隔<select v-model.number="s.interval"><option v-for="k in [2,3,4,6]" :key="k" :value="k">每 {{k}} 步</option></select></label>
        <label>中断时已完成<b>{{s.failure}} 步</b><input type="range" min="1" max="11" v-model.number="s.failure"></label>
        <label>最近检查点状态<select v-model="s.state" :disabled="!plan.latest"><option v-for="(label,key) in status" :key="key" :value="key">{{label}}</option></select></label>
        <button class="text-link" @click="download"><Download :size="16"/>导出恢复 CSV</button>
      </template>
      <p class="note"><b>动手试试</b>{{hints[id]}}</p>
    </div>

    <div class="panel result">
      <div class="train-stats" aria-live="polite"><div v-for="[label,value] in metrics" :key="label">{{label}}<strong>{{value}}</strong></div></div>
      <template v-if="id==='mesh'">
        <h2>Rank {{s.rank}} 和谁在同一组？</h2>
        <p>每台机器放 8 个进程。点击任一编号选择进程，再点击下方通信组。深绿色是当前进程，浅绿色是它的同组成员。</p>
        <div class="machines">
          <div v-for="node in [0,1]" :key="node"><h3>节点 {{node}}</h3><div class="ranks">
            <button v-for="r in grid.ranks.slice(node*8,node*8+8)" :key="r.id" :class="{peer:grid.groups[s.axis].includes(r.id)}" :aria-pressed="s.rank===r.id" :aria-label="'Rank '+r.id" @click="s.rank=r.id">{{r.id}}</button>
          </div></div>
        </div>
        <button class="members" v-for="(ids,axis) in grid.groups" :key="axis" :aria-pressed="s.axis===axis" @click="s.axis=axis"><b>{{axis}}</b><span>{{ids.join(' · ')}}</span><small>{{ids.some(n=>Math.floor(n/8)!==grid.curr.node)?'跨节点':'节点内'}}</small></button>
        <p class="note">坐标 (t, d, p) = ({{grid.curr.t}}, {{grid.curr.d}}, {{grid.curr.p}})。Rank = {{grid.curr.t}} + {{s.tp}} × ({{grid.curr.d}} + {{grid.dp}} × {{grid.curr.p}}) = {{s.rank}}。<br>每次更新使用 {{grid.dp}} 个数据副本 × {{s.micro}} 个微批 × 2 条样本。</p>
        <p>这里只启用 TP、DP、PP。各段等时，忽略通信，流水线气泡比例为 (PP − 1) / (微批数 + PP − 1)。分组编号约定见第 69 课。</p>
      </template>

      <template v-else-if="id==='shards'">
        <h2>前向计算时，哪些参数同时在场？</h2>
        <p>按层号点选当前组。深绿色表示正在计算，蓝色表示同时预取的下一组。每组完成后将工作参数重新分片。</p>
        <div class="layers">
          <button v-for="(row,i) in mem.rows" :key="i" :aria-pressed="s.group===i" :aria-label="'第 '+(i+1)+' 组'" :class="{prefetched:s.prefetch&&s.group+1===i}" @click="s.group=i"><span v-for="layer in s.layers" :key="layer">{{row.first+layer-1}}</span></button>
        </div>
        <div class="legend"><span>常驻分片</span><span>当前组</span><span>下一组</span><span>其他</span></div>
        <button v-for="(r,i) in mem.rows" :key="i" class="bars" :aria-pressed="i===s.group" @click="s.group=i">
          <span>组 {{i+1}}</span><span class="stack"><i v-for="(v,j) in [mem.resident,mem.full,r.next,mem.other]" :key="j" :style="{width:share(v,mem.peak)}"/></span><span>{{unit(r.total)}}</span>
        </button>
        <p class="note">第 {{s.group+1}} 组占用明细（MiB）<br>{{fmt(mem.resident)}} + {{fmt(mem.full)}} + {{fmt(group.next)}} + 1,024 = {{fmt(group.total)}}。{{s.group===mem.rows.length-1?'这一组位于末尾，没有下一组。':s.prefetch?'下一组的完整 BF16 参数也会占用空间。':'已关闭预取。'}}</p>
        <p>8 层，每层 2²⁶ 个参数。常驻 FP32 参数、梯度与两份 Adam 矩合计每参数 16 B，完整 BF16 工作参数另计。条形长度相对本方案峰值。这里只做前向预算，不含额外通信缓冲、内存碎片和反向峰值。</p>
      </template>

      <template v-else-if="id==='scaler'">
        <h2>一次尝试能否更新参数？</h2>
        <p>表中峰值为缩放前的正标量。点击任意一行，检查它是否超过教学模型的 FP16 上限。</p>
        <div class="scales"><span>次数</span><span>峰值</span><span>倍数</span><span>乘积</span><span>操作</span></div>
        <button class="scales" v-for="(r,i) in history" :key="i" :aria-pressed="s.index===i" @click="s.index=i">
          <span>{{r.attempt}}</span><span>{{r.peak}}</span><span>{{fmt(r.before)}}</span><span>{{fmt(r.product)}}</span><b :class="{warn:r.skip}">{{r.skip?'跳过':'更新'}}</b>
        </button>
        <p class="note">{{attempt.peak}} × {{fmt(attempt.before)}} = {{fmt(attempt.product)}} {{attempt.skip?'＞':'≤'}} 65,504。{{attempt.skip?'本次跳过，倍数减半，连续成功次数清零。':attempt.streak?'本次更新成功，连续成功 '+attempt.streak+' 次。':'达到增长间隔，下次倍数翻倍，计数清零。'}}截至本行共更新 {{attempt.updates}} 次。</p>
        <p>此模型只检查数值范围。真实 GradScaler 检查梯度中是否出现 Inf 或 NaN。梯度累积期间保持同一个倍数，整步结束时才决定是否更新。</p>
      </template>

      <template v-else>
        <h2>重启后从哪条样本读起？</h2>
        <p>共训练 12 步，每步两个进程各读 4 条。中断发生在第 {{s.failure}} 步完成后。方格下方标出当时已到保存时刻的检查点。</p>
        <div class="schedule"><div v-for="r in plan.rows" :key="r.step" :class="r.action">
          <small>第 {{r.step}} 步</small><b>{{events[r.action]}}</b><span>{{r.first}}–{{r.last}}</span><small>{{status[r.status] || '·'}}</small>
        </div></div>
        <p class="note"><template v-if="plan.latest">第 {{plan.latest}} 步{{status[s.state]}}。{{s.state==='complete'?'两份进程状态都可用。':s.state==='missing'?'缺少一个进程的文件，不能使用。':'两份文件都在，但缺少提交标记。'}}</template><template v-else>中断时还没到第一次保存。</template>{{plan.saved?'恢复第 '+plan.saved+' 步结束时的状态。':'从相同的初始状态重新开始。'}}下一次执行第 {{plan.saved+1}} 步。</p>
        <div class="samples" v-for="rank in [0,1]" :key="rank"><b>Rank {{rank}}</b><span v-for="k in 4" :key="k">{{plan.first+rank*4+k-1}}</span></div>
        <p>样本编号从 0 开始。假设早期检查点都已提交，只改变最近一次保存。CSV 中 keep、replay、new 分别代表保留、重放和首次计算。第 76 课用两个新启动的 CPU 进程验证这份计划。</p>
      </template>
    </div>
  </section>
</template>
<style scoped>
.training { display:grid; grid-template-columns:minmax(260px,1fr) minmax(0,2.05fr); gap:22px; align-items:start; color:var(--body); font-size:14px; font-variant-numeric:tabular-nums }
.panel { padding:clamp(16px,2vw,26px); min-width:0; border-radius:16px; border:1px solid var(--border) }
.line { display:flex; align-items:center; justify-content:space-between; flex-wrap:wrap; gap:8px; font-size:13px }
h2,h3,b { color:var(--ink) }
h2 { font-size:19px }
h3 { font-size:15px }
p { font-size:14px; line-height:1.8; margin:13px 0 }
p:last-child { margin-bottom:0 }
label { display:block; margin:20px 0; font-weight:500 }
label b { float:right }
input,select { display:block; width:100%; margin:9px 0 0; accent-color:var(--accent) }
select { border:1px solid var(--border); border-radius:8px; padding:9px; font-size:15px; color:var(--ink); background:var(--wash) }
.note { border-radius:10px; padding:14px; background:var(--wash); margin:18px 0 }
.note b { display:block; color:var(--accent); margin-bottom:4px }
.train-stats { display:grid; gap:8px }
.train-stats { grid-template-columns:repeat(3,minmax(0,1fr)); margin-bottom:22px }
.train-stats div { background:var(--tint); border-radius:10px; padding:12px; font-size:13px }
.train-stats strong { display:block; font-size:clamp(16px,1.5vw,21px); margin-top:4px; line-height:1.45; color:var(--accent) }
.training { --blue:#4b69c0; --warm:#ae520d; --sky:#edf2ff; --blue-ink:#294699 }
.dark .training { --warm:#ffb576; --sky:#253557; --blue-ink:#c1cfff }
.machines,.ranks,.members,.layers,.bars,.scales,.schedule,.samples { display:grid; gap:8px }
.machines { grid-template-columns:repeat(2,minmax(0,1fr)); margin:18px 0 }
.machines>div { border-radius:12px; padding:14px; background:var(--wash) }
.ranks { grid-template-columns:repeat(4,minmax(0,1fr)); gap:5px; margin-top:12px }
.ranks button,.steps button,.layers button { border:1px solid var(--border); border-radius:7px; background:var(--paper); padding:8px 0; color:var(--ink) }
.members,.bars,.scales { align-items:center; width:100%; padding:10px; border-radius:8px; border:1px solid transparent; font-size:14px }
.members { grid-template-columns:32px 1fr 54px; text-align:left }
.members small,.bars span:last-child { text-align:right }
.members span { overflow-wrap:anywhere }
.layers { grid-auto-flow:column; grid-auto-columns:1fr; gap:5px; margin:20px 0 }
.layers button { display:flex; justify-content:space-around; padding:10px 0 }
.layers .prefetched { background:var(--sky); border-color:var(--blue); color:var(--blue-ink) }
.legend { display:flex; flex-wrap:wrap; gap:6px 14px; margin:14px 0; font-size:12px }
.legend span { display:inline-flex; align-items:center; gap:5px }
.legend span:before { content:''; width:10px; height:10px; border-radius:3px }
.bars { grid-template-columns:38px 1fr 86px; text-align:left; font-size:13px }
.stack { display:flex; background:var(--border); overflow:hidden; height:18px; border-radius:4px }
.stack i:first-child,.legend span:first-child:before { background:#4c7779 }
.stack i:nth-child(2),.legend span:nth-child(2):before { background:var(--solid) }
.stack i:nth-child(3),.legend span:nth-child(3):before { background:var(--blue) }
.stack i:nth-child(4),.legend span:nth-child(4):before { background:#bdc9cb }
.steps { display:flex; gap:10px }
.steps button { display:flex; align-items:center; gap:6px; padding:7px 10px }
.scales { grid-template-columns:.7fr .7fr 1fr 1.3fr .8fr; text-align:right }
.scales span:first-child { text-align:left }
div.scales { color:var(--muted); font-size:13px }
.schedule { grid-template-columns:repeat(6,minmax(0,1fr)) }
.schedule>div { text-align:center; padding:9px 0; border-radius:8px; background:var(--wash); border:1px solid var(--border) }
.schedule b,.schedule span,.schedule small { display:block }
.schedule b { margin:4px 0 }
.schedule span { font:13px/1.6 var(--mono) }
.schedule small { font-size:12px }
.schedule .replay { background:var(--sky); color:var(--blue-ink); border-color:var(--blue) }
.schedule .replay b,.schedule .keep b { color:inherit }
.schedule .keep { background:var(--tint); color:var(--accent) }
.samples { grid-template-columns:72px repeat(4,minmax(0,1fr)); align-items:center; margin:8px 0 }
.samples span { padding:6px 0; border-radius:6px; color:var(--blue-ink); text-align:center; background:var(--sky) }
.ranks .peer,.members[aria-pressed=true],.bars[aria-pressed=true],.scales[aria-pressed=true] { background:var(--tint); border-color:var(--accent); color:var(--accent); font-weight:600 }
.ranks button[aria-pressed=true],.layers button[aria-pressed=true] { background:var(--solid); color:white; border-color:var(--solid); font-weight:600 }
.warn { color:var(--warm) }
button:hover:not(:disabled) { border-color:var(--accent) }
button:disabled,select:disabled { opacity:.55; cursor:default }
@media(max-width:850px) {
  .training { grid-template-columns:1fr; gap:16px }
  .controls { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:16px }
  .controls :is(.line,p,.text-link) { grid-column:1/-1 }
  .controls :is(label,p) { margin:0 }
}
@media(max-width:580px) {
  .controls,.machines { grid-template-columns:1fr }
  .schedule { grid-template-columns:repeat(4,minmax(0,1fr)); gap:5px }
  .result { padding:14px }
  .train-stats { gap:5px }
  .train-stats div { font-size:12px; padding:9px 6px }
  .train-stats strong { font-size:14px }
  .scales,.members,.bars,div.scales { gap:5px; padding:10px 4px; font-size:12px }
  .bars { grid-template-columns:30px 1fr 76px }
  .layers { gap:3px }
  .machines>div { padding:12px }
  h2 { font-size:17px }
}
@media(max-width:380px) {
  .train-stats strong { font-size:12px }
  .schedule { grid-template-columns:repeat(3,minmax(0,1fr)) }
}
</style>
