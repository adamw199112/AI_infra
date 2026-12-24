<script setup>
import { computed, ref, watch } from 'vue'
import { RotateCcw, Download } from '@lucide/vue'
import { backfill, locality, groupPlacement, policies, replay, queueCsv } from '../scheduling.mjs'
import jobs from '../jobs.json'

const {id}=defineProps({id:{type:String,required:true}})
const defaults={
  backfill:{cards:2,limit:8},
  locality:{mask:117,count:2,nic:'B'},
  gang:{capacity:4,a:3,b:3,atomic:true},
  tenants:{quota:4,delay:0,mode:'borrow',minute:6,job:'B1'}
}
const hints={
  backfill:'先试 10 分钟，再试 11 分钟。把申请改为 3 张卡后，缩短时限能让短作业提前吗？',
  locality:'点击右侧卡片切换空闲状态。先把 GPU 4、5 改为占用，再将网卡切到 A，看看可选组合和跨域卡数。',
  gang:'保留 4 张卡，让两份作业各要 3 张。两种方式下，实际能参加训练的卡数分别是多少？',
  tenants:'观察第 6 分钟。对比共享先到和配额优先借用，找出 A4 归还的两张卡给了谁。注意两个团队的最长等待。'
}
const s=ref({...defaults[id]})
const reset=()=>{s.value={...defaults[id]}}
const pct=(x,limit)=>100*x/limit+'%'
const names=Object.keys(policies)
const fill=computed(()=>backfill(s.value.cards,s.value.limit))
const scale=computed(()=>22+s.value.limit)
const place=computed(()=>locality(s.value.mask,s.value.count,s.value.nic))
const alternatives=computed(()=>[false,true].map(atomic=>groupPlacement(s.value.capacity,s.value.a,s.value.b,atomic)))
const gang=atomic=>alternatives.value[Number(atomic)]
const group=computed(()=>gang(s.value.atomic))
const plans=computed(()=>Object.fromEntries(names.map(k=>[k,replay(jobs,k,s.value.quota,s.value.delay)])))
const plan=computed(()=>plans.value[s.value.mode])
const frame=computed(()=>plan.value.frames[s.value.minute])
const job=computed(()=>plan.value.rows.find(r=>r.id===s.value.job))
if(id==='tenants') watch(()=>plan.value.finish,end=>{s.value.minute=Math.min(s.value.minute,end-1)},{flush:'sync'})
const stats=computed(()=>{
  if(id==='backfill')return [['回填判断',fill.value.early?'可以':'等待'],['L 开始时刻',fill.value.start+' 分'],['H 开始时刻','10 分']]
  if(id==='locality')return [['可选组合',place.value.choices.length],['远端卡数',place.value.best?.remote??'—'],['跨域卡对',place.value.best?.pairs??'—']]
  if(id==='gang')return [['可训练作业',group.value.ready.length],['占卡等同伴',group.value.held+' 张'],['空闲设备',group.value.idle+' 张']]
  return [['全部完成',plan.value.finish+' 分'],['分配率',plan.value.occupancy.toFixed(2)+'%'],['B 最长等待',plan.value.B.max+' 分']]
})
function download() {
  const a=document.createElement('a')
  a.href=URL.createObjectURL(new Blob([queueCsv(plan.value.rows)],{type:'text/csv;charset=utf-8'}))
  a.download='jobs-'+s.value.mode+'-a'+s.value.quota+'-bdelay'+s.value.delay+'.csv'
  a.click()
  setTimeout(()=>URL.revokeObjectURL(a.href),1000)
}
</script>

<template>
  <section class="scheduler">
    <div class="panel">
      <div class="between"><h2>实验参数</h2><button class="text-link" @click="reset"><RotateCcw :size="15"/>重置</button></div>
      <template v-if="id==='backfill'">
        <label>短作业申请卡数<select v-model.number="s.cards"><option v-for="n in 4" :value="n" :key="n">{{n}} 张</option></select></label>
        <label>短作业申报时限 <b>{{s.limit}} 分钟</b><input type="range" min="1" max="16" v-model.number="s.limit"></label>
        <p>8 张卡中有 6 张正在使用，直到第 10 分钟。队首 H 要全部 8 张，运行 12 分钟。短作业 L 在第 0 分钟到达。</p>
      </template>
      <template v-else-if="id==='locality'">
        <label>需要的 GPU 数<select v-model.number="s.count"><option v-for="n in 4" :key="n" :value="n">{{n}} 张</option></select></label>
        <label>通信网卡所在域<select v-model="s.nic"><option>A</option><option>B</option></select></label>
        <p>只在空闲的独占设备中选卡。先比较远离网卡的卡数，再比较跨域卡对数，最后按卡号从小到大打破平局。</p>
      </template>
      <template v-else-if="id==='gang'">
        <label>空闲 GPU 总数 <b>{{s.capacity}} 张</b><input type="range" min="2" max="8" v-model.number="s.capacity"></label>
        <label>作业 A 成员数<select v-model.number="s.a"><option v-for="n in [2,3,4]" :key="n">{{n}}</option></select></label>
        <label>作业 B 成员数<select v-model.number="s.b"><option v-for="n in [2,3,4]" :key="n">{{n}}</option></select></label>
        <p>每个成员需要一张卡。每份作业都必须集齐所有成员才能开始训练。</p>
      </template>
      <template v-else>
        <label>队列策略<select v-model="s.mode"><option v-for="k in names" :key="k" :value="k">{{policies[k]}}</option></select></label>
        <label>名义配额<select v-model.number="s.quota"><option v-for="n in [2,3,4,5,6]" :value="n" :key="n">A {{n}} 张 · B {{8-n}} 张</option></select></label>
        <label>B 整体推迟到达 <b>{{s.delay}} 分钟</b><input type="range" min="0" max="8" v-model.number="s.delay"></label>
        <label>观察时刻 <b>第 {{s.minute}} 分钟</b><input type="range" min="0" :max="plan.finish-1" v-model.number="s.minute"></label>
        <button class="text-link" @click="download"><Download :size="16"/>导出作业 CSV</button>
      </template>
      <div class="note"><b>动手试试</b>{{hints[id]}}</div>
    </div>
    <div class="panel report">
      <div class="sched-stats" aria-live="polite">
        <div v-for="[k,v] in stats" :key="k">{{k}}<strong>{{v}}</strong></div>
      </div>

      <template v-if="id==='backfill'">
        <h2>短作业能放进预约前的空档吗？</h2>
        <p>横轴是分钟，每行代表一张 GPU。灰色是已有作业，蓝色是队首 H，绿色是候选 L，浅色表示空闲。</p>
        <div v-for="early in [false,true]" :key="String(early)" class="window">
          <h3>{{early?'保护预约的回填':'严格先来先服务'}} · 第 {{early?fill.finish:scale}} 分钟完成</h3>
          <div class="ticks"><span>0</span><span :style="{left:pct(10,scale)}">10</span><span :style="{left:pct(22,scale)}">22</span><span v-if="s.limit>=5">{{scale}}</span></div>
          <div class="raster" :aria-label="early?'回填排布':'先来先服务排布'">
            <div class="strip" v-for="n in 8" :key="n">
              <i v-if="n>2" class="prior" :style="{width:pct(10,scale)}"></i>
              <i class="blue" :style="{left:pct(10,scale),width:pct(12,scale)}"></i>
              <i v-if="n<=s.cards" class="green" :style="{left:pct(early?fill.start:22,scale),width:pct(s.limit,scale)}"></i>
            </div>
          </div>
        </div>
        <div class="note"><b>{{!fill.fits?'空闲卡不够':!fill.inTime?'时限越过预约':'回填成功 · L 提前 22 分钟启动'}}</b>
          {{!fill.fits?'当前只剩 2 张空闲卡，L 需要 '+s.cards+' 张。':!fill.inTime?'L 不能保证在第 10 分钟前或恰好在该时刻归还全部卡。':'L 到第 '+fill.end+' 分钟结束，H 仍能按预约启动。'}}
          前 10 分钟还剩 {{fill.idle}} GPU·分钟未分配。
        </div>
        <p>简化模型假定作业运行到申报时限，无抢占和启动开销。缩短时限前应先确认作业能按时完成。</p>
      </template>

      <template v-else-if="id==='locality'">
        <h2>为网卡 {{s.nic}} 选择一组 GPU</h2>
        <p>点击卡片切换占用。绿色为拓扑方案选中的设备，两个框分别表示同一台机器的两个 NUMA 域。</p>
        <div v-for="(domain,d) in ['A','B']" :key="domain" class="domain" :class="{local:s.nic===domain}">
          <div class="between"><b>域 {{domain}}</b><span>{{s.nic===domain?'● 通信网卡在这里':'远端'}}</span></div>
          <div class="devices">
            <button v-for="i in [0,1,2,3].map(k=>k+4*d)" :key="i" :aria-label="'GPU '+i+' 空闲'" :aria-pressed="!!(s.mask&(1<<i))" :class="{pick:place.best?.ids.includes(i)}" @click="s.mask^=1<<i">
              <strong>GPU {{i}}</strong>{{!(s.mask&(1<<i))?'占用':place.best?.ids.includes(i)?'选中':'空闲'}}
            </button>
          </div>
        </div>
        <template v-if="place.best">
          <div class="compare-table">
            <div><span>策略</span><span>卡号</span><span>远端卡</span><span>跨域卡对</span></div>
            <div v-for="(p,i) in [place.first,place.best]" :key="i"><b>{{i?'按拓扑':'按编号'}}</b><span>{{p.ids.join('、')}}</span><span>{{p.remote}}</span><span>{{p.pairs}}</span></div>
          </div>
          <p class="note">拓扑方案少用 {{place.first.remote-place.best.remote}} 张远端卡。跨域卡对按两域所选卡数相乘计算。当前没有建模具体互连、竞争和带宽。</p>
        </template>
        <p class="note" v-else>空闲设备不足 {{s.count}} 张。请释放更多卡，或减少任务需要的 GPU 数量。</p>
      </template>

      <template v-else-if="id==='gang'">
        <h2>卡分完了，训练能启动吗？</h2>
        <p>只看第一轮分配。逐个分配会交替考虑 A、B 的成员。整组准入先尝试 A，放不下就跳过它再试 B。</p>
        <button v-for="atomic in [false,true]" :key="String(atomic)" class="layout" :aria-pressed="s.atomic===atomic" @click="s.atomic=atomic">
          <span class="between"><b>{{atomic?'整组准入':'逐个分配'}}</b><span>能训练的作业　{{gang(atomic).ready.join('、')||'无'}}</span></span>
          <span class="devices">
            <span v-for="i in s.capacity" :key="i" :class="!gang(atomic).slots[i-1]?'empty':gang(atomic).ready.includes(gang(atomic).slots[i-1][0])?'pick':'held'">
              <strong>{{gang(atomic).slots[i-1]||'空闲'}}</strong>卡 {{i-1}}
            </span>
          </span>
        </button>
        <p>绿色表示成员已凑齐，橙色表示占用了卡但还缺同伴。点选一种策略，查看各作业分到了多少张卡。</p>
        <div class="note"><b>{{s.atomic?'整组准入':'逐个分配'}} · {{s.capacity-group.held-group.idle}} 张卡可用于训练</b>
          作业 A 拿到 {{group.have.A}} / {{s.a}} 张，作业 B 拿到 {{group.have.B}} / {{s.b}} 张。
          {{group.held?'部分成员仍在等同伴，模型中没有主动释放或超时重排。':'当前没有不完整作业持有设备。'}}
        </div>
      </template>

      <template v-else>
        <h2>第 {{s.minute}} 分钟，谁拿到了卡？</h2>
        <p>8 张卡，13 份模拟作业。每分钟先释放，再处理到达并分配。绿色为团队 A，蓝色为 B，浅色为空闲。点选任意一列查看当时的队列。</p>
        <div class="history">
          <button v-for="f in plan.frames" :key="f.t" :aria-label="'查看第 '+f.t+' 分钟'" :aria-pressed="s.minute===f.t" @click="s.minute=f.t">
            <i v-for="i in 8" :key="i" :class="i<=f.A?'green':i<=f.A+f.B?'blue':''"></i>
          </button>
        </div>
        <div class="between"><span>0 分</span><b>A {{frame.A}} 张 · B {{frame.B}} 张 · 空闲 {{8-frame.A-frame.B}} 张</b><span>{{plan.finish}} 分</span></div>
        <div class="note">
          <b>等待中　{{frame.queue.join('、')||'无'}}</b>
          正在运行　{{plan.rows.filter(r=>r.start<=s.minute&&s.minute<r.end).map(r=>r.id).join('、')||'无'}}
        </div>
        <h3>三种策略 · 同一份作业清单</h3>
        <div class="compare-table plans">
          <div><span>策略</span><span>完成</span><span>A 最长等</span><span>B 最长等</span></div>
          <button v-for="k in names" :key="k" @click="s.mode=k" :aria-pressed="s.mode===k"><span>{{policies[k]}}</span><span>{{plans[k].finish}} 分</span><span>{{plans[k].A.max}} 分</span><span>{{plans[k].B.max}} 分</span></button>
        </div>
        <p>{{s.mode==='shared'?'共享先到不使用名义配额，比较能放下的两队队首。':s.mode==='fixed'?'固定配额禁止跨团队借卡。':'优先照顾能在自身配额内启动的队首，空闲可借用，已启动的作业不会被抢占。'}}分配率按 {{plan.allocated}} GPU·分钟除以 8 张卡乘总时长计算，无法代表计算单元的忙碌程度。</p>
        <label>跟踪作业<select v-model="s.job"><option v-for="r in plan.rows" :key="r.id">{{r.id}}</option></select></label>
        <p class="note">{{job.id}} 申请 {{job.gpus}} 张卡，第 {{job.arrival}} 分钟到达，等待 <b>{{job.wait}} 分钟</b>，第 {{job.start}} 分钟启动，第 {{job.end}} 分钟完成。</p>
      </template>
    </div>
  </section>
</template>
<style scoped>
.scheduler {
  display:grid; grid-template-columns:minmax(264px,1fr) minmax(0,2.12fr); gap:22px; align-items:start;
  color:var(--body); font-size:14px; font-variant-numeric:tabular-nums;
  --blue:#3d62b3; --orange:#af4919; --sand:#ffe0bf; --bar:#078263
}
.dark .scheduler { --orange:#ffb77c; --sand:#724125; --blue:#547ccd; --bar:#138068 }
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
.between { display:flex; align-items:center; gap:8px }
.between { justify-content:space-between; flex-wrap:wrap; font-size:13px }
.note { padding:14px; background:var(--wash); border-radius:10px; margin:18px 0; line-height:1.8 }
.note b { color:var(--accent) }
div.note b { display:block; margin-bottom:4px }
.sched-stats { display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:8px; margin-bottom:22px }
.sched-stats div { background:var(--tint); padding:12px; border-radius:10px; font-size:13px }
.sched-stats strong { display:block; font-size:clamp(16px,1.32vw,19px); color:var(--accent); margin-top:4px; line-height:1.45; overflow-wrap:anywhere }
.strip { height:11px; position:relative; background:var(--wash); border-radius:3px; margin-top:3px }
.strip i { position:absolute; left:0; height:100%; border-radius:3px }
.prior { background:var(--muted) }
.scheduler .blue { background:var(--blue) }
.scheduler .green { background:var(--bar) }
.ticks { display:flex; justify-content:space-between; color:var(--muted); font-size:12px; position:relative }
.ticks span[style] { position:absolute; transform:translateX(-50%) }
.domain,.layout { display:block; width:100%; padding:14px; margin:12px 0; border:1px solid var(--border); border-radius:12px }
.local,.layout[aria-pressed=true],.plans button[aria-pressed=true] { border-color:var(--accent); background:var(--tint); color:var(--accent) }
.devices { display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:8px; margin-top:10px }
.devices>* { background:var(--paper); text-align:center; padding:10px 0; border:1px solid var(--border); border-radius:8px; color:var(--body); font-size:13px }
.devices strong { display:block; font-size:15px; margin-bottom:2px }
.devices [aria-pressed=false],.empty { border-style:dashed; background:var(--wash); color:var(--muted) }
.devices .pick { color:white; background:var(--bar); border-color:transparent }
.devices .held { color:var(--orange); background:var(--sand); border-color:transparent }
.devices button:hover,.layout:hover,.plans button:hover { border-color:var(--accent) }
.compare-table { display:grid; gap:4px; margin:18px 0; font-size:13px }
.compare-table>* { display:grid; grid-template-columns:1fr 1.6fr 1fr 1fr; align-items:center; gap:4px; text-align:right; padding:10px; border:1px solid transparent; border-radius:8px; background:var(--wash) }
.compare-table>*:first-child { background:transparent; color:var(--muted) }
.compare-table>*>:first-child { text-align:left }
.plans>* { grid-template-columns:1.5fr .8fr 1fr 1fr }
.history { display:flex; gap:2px; height:152px; margin:20px 0 10px }
.history button { flex:1; display:flex; flex-direction:column-reverse; gap:2px; border-radius:4px }
.history button[aria-pressed=true],.history button:hover { outline:2px solid var(--ink); outline-offset:1px }
.history i { flex:1; background:var(--wash); border-radius:2px; width:100% }
@media(max-width:810px){ .scheduler { grid-template-columns:minmax(0,1fr); gap:16px } }
@media(max-width:560px){
  .sched-stats { gap:5px }
  .sched-stats div { padding:10px 5px; font-size:12px }
  .sched-stats strong { font-size:14px }
  .between { font-size:12px; gap:4px }
  .domain,.layout { padding:10px }
  .devices { gap:4px }
  .devices>* { font-size:12px; padding:8px 0 }
  .devices strong { font-size:13px }
  .compare-table { font-size:12px }
  .compare-table>* { padding:10px 4px; gap:3px }
  .history { height:128px }
}
@media(max-width:380px){
  .sched-stats strong { font-size:13px }
  .compare-table { font-size:11px }
  .devices strong { font-size:12px }
}
</style>
