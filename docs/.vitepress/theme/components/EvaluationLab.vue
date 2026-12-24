<script setup>
import { computed,ref } from 'vue'
import { RotateCcw,Download } from '@lucide/vue'
import { scenarios,changes,manifest,rules,sampling,positions,judging,resample,groups,release,reportCsv } from '../evaluation.mjs'
import data from '../evaluation.json'

const {id}=defineProps({id:{type:String,required:true}})
const defaults={
  manifest:{scenario:'broken',change:'none'},
  'pass-k':{rule:'normal',k:2,q:0,attempt:1},
  paired:{mode:'judge',swapped:false,grouped:false,seed:42},
  regression:{weight:40,min:25,drop:5,latency:900,cost:25,question:'K03'}
}
const hints={
  manifest:'先选完整清单，把改动从评分规则切到对话模板。为什么同一批题号要重新生成？',
  'pass-k':'保持 k 为 2，切换三种规则。点 Q3 的第 4 条回答，为什么从答错变成解析失败，仍要计入分母？',
  paired:'交换左右位置，追踪 Q4 的赢家。再切到重采样，把抽样单位从题目改为题组，观察区间宽度。',
  regression:'把延迟上限放宽到 1,040 毫秒，再把最低题数降到 20。观察关键业务的结论，找出退步题号。'
}
const s=ref({...defaults[id]})
const reset=()=>{s.value={...defaults[id]}}
const fmt=n=>String(Number(n.toFixed(2)))
const pct=n=>fmt(n)+'%'
const diff=n=>(n>0?'+':'')+fmt(n)
const color=x=>['未通过','翻转','错误','胜平变化','解析失败'].includes(x)?'fail':['通过','稳定','正确'].includes(x)?'good':'muted'
const list=computed(()=>manifest(s.value.scenario,s.value.change))
const samples=computed(()=>sampling(s.value.rule,s.value.k))
const selected=computed(()=>samples.value.rows[s.value.q].items[s.value.attempt])
const judge=computed(()=>judging(s.value.swapped))
const boot=computed(()=>resample(s.value.grouped,s.value.seed))
const peak=computed(()=>Math.max(...boot.value.bins))
const audit=computed(()=>release(data,s.value))
const question=computed(()=>audit.value.rows.find(r=>r.id===s.value.question))
const outcome=r=>r.candidate>r.base?'新增正确':r.candidate<r.base?'退步':r.base?'都对':'都错'
const observed=computed(()=>{
  const r=audit.value,{min,drop,latency,cost}=s.value
  return [diff(r.diff)+' 个百分点 · 要求不下降',
    ...r.parts.map(p=>p.n<min?p.n+' 题，至少 '+min+' 题':diff(p.diff)+' 个百分点，最多降 '+drop),
    r.p95+' ms，上限 '+latency,r.price.toFixed(2)+' 元，上限 '+cost]
})
const stats=computed(()=>{
  if(id==='manifest')return [['可对齐',list.value.matched+' 题'],['复用回答',list.value.reused+' 题'],['重新生成',list.value.rerun.length+' 题']]
  if(id==='pass-k')return [['首次命中',pct(100*samples.value.first)],['pass@'+s.value.k,pct(100*samples.value.score)],['期望 token',samples.value.expectedTokens]]
  if(id==='paired'){
    if(s.value.mode==='judge')return [['A 获胜',judge.value.A+' 题'],['B 获胜',judge.value.B+' 题'],['平局 / 无效',judge.value.ties+' / '+judge.value.invalid]]
    return [['正确率差值','+2 pp'],['区间下界',diff(boot.value.low)+' pp'],['区间上界',diff(boot.value.high)+' pp']]
  }
  return [['加权总分',pct(audit.value.candidate)],['变化',diff(audit.value.diff)+' pp'],['发布验收',audit.value.status]]
})
function download(detail){
  const a=document.createElement('a')
  a.href=URL.createObjectURL(new Blob([reportCsv(audit.value,s.value,detail)],{type:'text/csv;charset=utf-8'}))
  a.download='evaluation-'+(detail?'detail':'summary')+'.csv'
  a.click()
  setTimeout(()=>URL.revokeObjectURL(a.href),1000)
}
</script>
<template>
  <section class="evaluation">
    <div class="panel">
      <div class="between"><h2>实验参数</h2><button class="text-link" @click="reset"><RotateCcw :size="15"/>重置</button></div>
      <template v-if="id==='manifest'">
        <label>候选记录<select v-model="s.scenario"><option v-for="(name,key) in scenarios" :key="key" :value="key">{{name}}</option></select></label>
        <label>重跑时的改动<select v-model="s.change"><option v-for="(name,key) in changes" :key="key" :value="key">{{name}}</option></select></label>
        <p>目标清单有 Q1 至 Q5 五题。候选回答来自一次旧运行，每题只应有一条有效记录。额外的题目单独隔离。</p>
      </template>
      <template v-else-if="id==='pass-k'">
        <label>计分规则<select v-model="s.rule"><option v-for="(name,key) in rules" :key="key" :value="key">{{name}}</option></select></label>
        <label>每题尝试数 k <b>{{s.k}} 次</b><input type="range" min="1" max="4" v-model.number="s.k"></label>
        <p>{{s.rule==='strict'?'逐字匹配，不删首尾空格，区分大小写。':s.rule==='normal'?'去掉首尾空白，再把整条回答转为大写。':'接受单个 A–D 选项，或仅含 answer 字段且值为单个选项的 JSON 对象。忽略字母大小写。'}}超时始终占一次尝试。</p>
      </template>
      <template v-else-if="id==='paired'">
        <label>评测视图<select v-model="s.mode"><option value="judge">裁判换序</option><option value="bootstrap">配对重采样</option></select></label>
        <template v-if="s.mode==='judge'">
          <label><input type="checkbox" v-model="s.swapped">交换左右位置</label>
          <div class="sides"><span>左侧<b>{{s.swapped?'B':'A'}}</b></span><span>右侧<b>{{s.swapped?'A':'B'}}</b></span></div>
          <p>基线为 A，候选为 B。两次盲评隐藏模型名称，原始记录只包含选中位置、平局或无效。</p>
        </template>
        <template v-else>
          <label>抽样单位<select v-model="s.grouped"><option :value="false">单题 · 100 题</option><option :value="true">题组 · 每组 5 题</option></select></label>
          <label>随机种子<select v-model.number="s.seed"><option v-for="seed in [42,7,2026]" :key="seed" :value="seed">{{seed}}</option></select></label>
          <p>使用另一份 100 题的合成记录。每轮有放回地抽取 {{s.grouped?20:100}} 个单位，保留同一道题的两个回答。重复 2,000 轮。</p>
        </template>
      </template>
      <template v-else>
        <label>关键业务流量 <b>{{s.weight}}%</b><input type="range" min="10" max="90" step="5" v-model.number="s.weight"></label>
        <label>每组最低题数<select v-model.number="s.min"><option v-for="n in [10,20,25,40]" :key="n" :value="n">{{n}} 题</option></select></label>
        <label>允许分组下降 <b>{{s.drop}} 个百分点</b><input type="range" min="0" max="20" step="5" v-model.number="s.drop"></label>
        <label>P95 延迟上限 <b>{{s.latency}} ms</b><input type="range" min="800" max="1200" step="20" v-model.number="s.latency"></label>
        <label>每千次费用上限 <b>{{s.cost}} 元</b><input type="range" min="15" max="30" v-model.number="s.cost"></label>
        <div class="exports"><button class="text-link" @click="download(false)"><Download :size="15"/>导出分组 CSV</button>
          <button class="text-link" @click="download(true)"><Download :size="15"/>导出逐题 CSV</button></div>
      </template>
      <div class="note"><b>动手试试</b>{{hints[id]}}</div>
    </div>
    <div class="panel report">
      <div class="eval-stats" aria-live="polite"><div v-for="[k,v] in stats" :key="k">{{k}}<strong :class="{fail:v==='未通过',muted:v==='证据不足'}">{{v}}</strong></div></div>
      <template v-if="id==='manifest'">
        <h2>五行记录能对齐几道题？</h2>
        <div class="ids"><span>目标</span><b v-for="i in 5" :key="i">Q{{i}}</b></div>
        <div class="ids"><span>候选</span><b v-for="(name,i) in list.received" :key="i" :class="list.rows.find(r=>r.id===name).status==='可对齐'?'hit':'lose'">{{name}}</b></div>
        <h3>按题号核对旧记录</h3>
        <table><thead><tr><th>题号</th><th>记录数</th><th>清单核对</th><th>下一步</th></tr></thead>
          <tbody><tr v-for="r in list.rows" :key="r.id"><td>{{r.id}}</td><td>{{r.count}}</td><td :class="r.status==='可对齐'?'good':'fail'">{{r.status}}</td><td>{{r.action}}</td></tr></tbody>
        </table>
        <div class="note"><b>需要重新生成的题目</b>{{list.rerun.join('、')||'无'}}<br>{{s.change==='none'?'配置相同，只有输入一致、记录唯一且有效的题目可以复用原得分。':s.change==='score'?'评分规则变化，合格的原始回答能保留，但必须重新评分。':changes[s.change]+'变化，实验按保守规则重跑全部目标题。'}}</div>
        <p>「可对齐」只检查清单、输入和输出，不代表能沿用缓存。遇到重复记录，先检查重试历史。这里假设无法确认哪条有效，重新生成一次。</p>
      </template>
      <template v-else-if="id==='pass-k'">
        <h2>同一批回答，换规则能差多少？</h2>
        <p>每题已采样四次。从中等概率抽 {{s.k}} 条，估计至少命中一次的概率。点击任一格查看原始输出。</p>
        <div class="answers" v-for="(r,i) in samples.rows" :key="r.gold">
          <div class="between"><b>Q{{i+1}} · 正解 {{r.gold}}</b><span>{{r.hits}} / 4 命中　pass@{{s.k}} · {{pct(100*r.pass)}}</span></div>
          <div class="tiles">
            <button v-for="(v,j) in r.items" :key="j" :class="v.status==='正确'?'hit':v.status==='错误'?'lose':''" :aria-label="'Q'+(i+1)+' 第 '+(j+1)+' 次'" :aria-pressed="s.q===i&&s.attempt===j" @click="s.q=i;s.attempt=j">第 {{j+1}} 次<b>{{v.status}}</b></button>
          </div>
          <small v-if="s.rule==='structured'">四次投票结果　{{r.vote}}</small>
        </div>
        <div class="note"><b>Q{{s.q+1}} · 第 {{s.attempt+1}} 次 · {{selected.status}}</b>
          原文 <code>{{selected.raw===null?'无响应':JSON.stringify(selected.raw)}}</code><br>计分输入 <code>{{selected.answer??'无'}}</code>　生成 {{selected.tokens}} token
        </div>
        <div class="counts"><span v-for="(v,k) in samples.counts" :key="k">{{k}} {{v}}</span></div>
        <p>三题的 pass@{{s.k}} 取等权平均。首次命中只看第一条，投票只在结构化模式下使用四条记录，忽略无效票，最高票并列时弃权。</p>
        <p>完整日志已消耗 27 个生成 token。随机抽取每题 {{s.k}} 条的期望是 {{samples.expectedTokens}} 个，实际截取每题前 {{s.k}} 条共 {{samples.prefixTokens}} 个。</p>
      </template>
<template v-else-if="id==='paired'">
        <template v-if="s.mode==='judge'">
          <h2>同一对回答，换边后谁赢？</h2>
          <p>高亮列为本次裁决。先把裁判选中的位置还原成 A 或 B，再对照两轮结果。</p>
          <table><thead><tr><th>题号</th><th>选中位置</th><th>原序</th><th>换序</th><th>两轮对比</th></tr></thead>
            <tbody><tr v-for="r in judge.rows" :key="r.id"><td>{{r.id}}</td><td>{{positions[r.raw]}}</td>
              <td :class="{hit:!s.swapped}">{{r.a}}</td><td :class="{hit:s.swapped}">{{r.b}}</td>
              <td :class="color(r.kind)">{{r.kind}}</td></tr></tbody>
          </table>
          <div class="note"><b>Q4 · 选中{{positions[judge.rows[3].raw]}}侧 → {{judge.rows[3].pick}} 获胜</b>Q4 两次都选左侧，Q5 两次都选右侧。两题的赢家都翻转了，汇总票数里却相互抵消。</div>
          <p>8 题中，3 题赢家稳定，2 题翻转，1 题两次都平，1 题在胜负与平局间变化，1 题有无效裁决。把有分歧的题目交给人工复核。</p>
        </template>
        <template v-else>
          <h2>重抽一批题，还能提高 2 个百分点吗？</h2>
          <div class="counts"><span>都对 60</span><span>新增正确 12</span><span>退步 10</span><span>都错 18</span></div>
          <p>基线 70% → 候选 72%。下图每列宽 2 个百分点，左右两端合并了各自的尾部。柱高表示出现轮数。</p>
          <div class="hist" role="img" :aria-label="'抽样差值分布，95% 区间从 '+boot.low+' 到 '+boot.high+' 个百分点'">
            <i v-for="(n,i) in boot.bins" :key="i" :title="(i===0?'小于 −38':i===40?'至少 40':(2*i-40)+' 至 '+(2*i-39))+' pp · '+n+' 轮'" :class="{negative:i<20}" :style="{height:100*n/peak+'%'}"></i>
          </div>
          <div class="between"><span>−40</span><span>0</span><span>+40</span></div>
          <div class="note"><b>按{{s.grouped?'题组':'单题'}}抽样 · 95% 区间 [{{diff(boot.low)}}, {{diff(boot.high)}}] pp</b>第一轮差值为 {{diff(boot.first)}} 个百分点。把 2,000 个差值从小到大排序，取第 50 和第 1,950 个。区间包含零，现有数据不足以确认候选稳定领先。</div>
          <p>pp 表示百分点。本例把有相同变化的题集中放在相邻位置。每 5 题一组抽取时，组内变化一起出现，区间会更宽。实际评测要按共享材料或会话确定题组。</p>
        </template>
      </template>
      <template v-else>
        <h2>正确率 {{pct(audit.base)}} → {{pct(audit.candidate)}}</h2>
        <p>常规问答占 {{100-s.weight}}%，关键业务占 {{s.weight}}%。pp 表示百分点，下方费用按千次请求计算。</p>
        <div class="checks">
          <div v-for="(c,i) in audit.checks" :key="c.id"><b>{{c.name}}</b><span>{{observed[i]}}</span><strong :class="color(c.status)">{{c.status}}</strong></div>
        </div>
        <p>任一项未通过就暂缓发布。没有失败项时，样本不足的组仍需补测。全部通过也只代表这份合成记录满足设定条件。</p>
        <h3>哪些题从答对变成答错？</h3>
        <div class="counts"><span class="hit">＋ 新增正确</span><span class="lose">− 退步</span><span class="both">都对</span><span>都错</span></div>
        <div class="slice" v-for="p in audit.parts" :key="p.group">
          <div class="between"><b>{{groups[p.group]}} · {{p.n}} 题</b><span>{{pct(100*p.base/p.n)}} → {{pct(100*p.candidate/p.n)}}（{{diff(p.diff)}} pp）</span></div>
          <div class="scale" aria-hidden="true">
            <i class="whisker" :style="{left:pct(p.interval[0]),width:pct(p.interval[1]-p.interval[0])}"></i>
            <i class="baseline" :style="{left:pct(100*p.base/p.n)}"></i>
            <i class="dot" :style="{left:pct(100*p.candidate/p.n)}"></i>
          </div>
          <div class="between axis"><span>0%</span><span>Wilson 95% · {{pct(p.interval[0])}}–{{pct(p.interval[1])}}</span><span>100%</span></div>
          <div class="quiz-grid">
            <button v-for="r in p.items" :key="r.id" :class="r.candidate>r.base?'hit':r.candidate<r.base?'lose':r.base?'both':''"
              :aria-label="r.id+' '+outcome(r)" :aria-pressed="s.question===r.id" @click="s.question=r.id">{{r.candidate>r.base?'+':r.candidate<r.base?'−':''}}{{r.id}}</button>
          </div>
          <small>退步题号　{{p.regressions.join('、')||'无'}}</small>
        </div>
        <div class="note" aria-live="polite"><b>{{question.id}} · {{outcome(question)}} · {{question.base?'对':'错'}} → {{question.candidate?'对':'错'}}</b>候选耗时 {{question.ms}} ms，费用 {{(question.milli_yuan/1000).toFixed(3)}} 元。点击不同题号查看记录。</div>
        <p>竖线标记基线，圆点标记候选。横条估计候选组内正确率的范围，不能直接用作两版差值的置信区间。P95 按全部请求的累计流量计算。</p>
      </template>
    </div>
  </section>
</template>
<style scoped>
.evaluation {
  display:grid; grid-template-columns:minmax(264px,1fr) minmax(0,2.12fr); gap:22px; align-items:start;
  color:var(--body); font-size:14px; font-variant-numeric:tabular-nums;
  --green:#087e61; --gold:#d7842e;
}
.panel { border:1px solid var(--border); border-radius:16px; padding:clamp(16px,2vw,26px); min-width:0 }
h2,h3,b { color:var(--ink) }
h2 { font-size:19px; text-wrap:balance }
h3 { font-size:16px; margin:20px 0 12px }
p { margin:14px 0; line-height:1.8 }
.panel>:last-child { margin-bottom:0 }
label { display:block; font-weight:500; margin:20px 0 }
label b { float:right }
input,select { accent-color:var(--accent) }
input[type=checkbox] { width:16px; height:16px; vertical-align:-3px; margin:0 9px 0 0 }
label:has(:disabled) { color:var(--muted) }
input[type=range],select { width:100%; display:block; margin:9px 0 0 }
select { padding:9px 8px; border-radius:8px; font-size:15px; color:var(--ink); background:var(--wash); border:1px solid var(--border) }
.between { display:flex; align-items:center; gap:6px; justify-content:space-between; flex-wrap:wrap; font-size:13px }
.note { padding:14px; background:var(--wash); border-radius:10px; margin:16px 0; line-height:1.8 }
.note b { display:block; color:var(--accent); margin-bottom:4px }
.eval-stats { display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:8px; margin-bottom:22px }
.eval-stats div { background:var(--tint); padding:12px; border-radius:10px; font-size:13px }
.eval-stats strong { display:block; font-size:clamp(16px,1.32vw,19px); color:var(--accent); margin-top:4px; line-height:1.45; overflow-wrap:anywhere }
.exports,.counts,.sides,.tiles { display:flex; gap:7px; margin:12px 0; flex-wrap:wrap }
.exports { flex-direction:column; align-items:start; gap:12px }
.sides span,.tiles button,.counts span,.quiz-grid button { background:var(--wash); border-radius:6px; text-align:center; padding:6px 9px; font-size:13px }
.sides span,.tiles button { flex:1; padding:9px 0 }
.sides b,.tiles b { display:block; margin-top:4px; color:inherit }
.sides b { font-size:20px; color:var(--accent) }
.note { overflow-wrap:anywhere }
.note code { font-family:monospace; white-space:pre-wrap }
table { width:100%; border-collapse:collapse; text-align:center; margin:14px 0 }
th { font-weight:500; background:var(--wash) }
th,td { text-align:center; padding:10px 2px; border-bottom:1px solid var(--border); font-size:14px }
.ids { display:grid; grid-template-columns:1fr repeat(5,1fr); gap:6px; align-items:center; margin:10px 0; font-size:13px }
.ids b { background:var(--wash); padding:9px 0; border-radius:6px; text-align:center }
.answers,.slice { padding:16px 0; border-bottom:1px solid var(--border) }
small { font-size:13px }
.evaluation .good { color:var(--accent) }
.evaluation .fail { color:#ad480f }
:global(.dark .evaluation .fail) { color:#ffbc88 }
.evaluation .muted,.axis,small { color:var(--muted) }
.evaluation .hit { background:var(--tint); color:var(--accent) }
.evaluation .lose { background:#ffebda; color:#943907 }
.evaluation .both { background:#e0eafc; color:#305399 }
.report button[aria-pressed=true],.report button:hover { outline:2px solid var(--ink); outline-offset:1px }
.hist { position:relative; height:185px; display:flex; align-items:end; gap:2px; background:var(--wash); border-bottom:1px solid var(--border); margin-bottom:8px }
.hist i { background:var(--green); flex:1; border-radius:3px 3px 0 0 }
.hist .negative { background:var(--gold) }
.hist::after { content:""; position:absolute; top:0; bottom:0; left:calc(2000% / 41); border-left:1px dashed var(--ink) }
.checks>div { display:grid; align-items:center; gap:8px; grid-template-columns:1.1fr 1.9fr auto; border-bottom:1px solid var(--border); padding:10px 0 }
.checks strong { text-align:right; min-width:4em }
.quiz-grid { display:grid; grid-template-columns:repeat(10,minmax(0,1fr)); gap:6px; margin:14px 0 10px }
.quiz-grid button { padding:7px 0; font-weight:500 }
.scale { height:8px; background:var(--wash); border-radius:5px; margin:17px 0 11px; position:relative }
.scale i { position:absolute; display:block }
.whisker { height:100%; border-radius:5px; background:#87cfbe }
.dot { width:12px; height:12px; top:-2px; margin-left:-6px; background:var(--green); border-radius:50% }
.baseline { width:2px; height:18px; top:-5px; background:var(--ink) }
.axis { font-size:12px }
@media(max-width:810px){ .evaluation { grid-template-columns:minmax(0,1fr); gap:16px } }
@media(max-width:560px){
  .eval-stats,.quiz-grid,.ids,.tiles { gap:5px }
  .eval-stats div { padding:10px 5px; font-size:12px }
  .eval-stats strong { font-size:14px }
  .between,td,th,.tiles button,.checks>div,.ids,.counts span { font-size:12px }
  .checks>div { grid-template-columns:1fr auto; gap:4px }
  .checks span { grid-row:2; grid-column:span 2 }
  .quiz-grid { grid-template-columns:repeat(5,minmax(0,1fr)) }
  .axis { font-size:11px }
  .note { padding:11px }
  .counts span { padding:5px 7px }
}
</style>
