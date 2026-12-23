<script setup>
import { computed, ref } from 'vue'
import { RotateCcw, Download, ChevronRight, Undo2 } from '@lucide/vue'
import { replayGuards, fusion, rewrite, rules, compileCost, costCsv, cpuSample } from '../compiler.mjs'

const {id} = defineProps({id:{type:String,required:true}})
const defaults = {
  guards:{dynamic:false,mixed:false,index:4},
  fusion:{elements:262144,mul:false,add:false,extra:false},
  passes:{x:-7,history:[]},
  'compile-cost':{eager:120,warm:40,extra:8000,calls:160,again:false}
}
const hints = {
  guards:'让批大小变化，观察第 5 次调用。保持动态形状，改用混合数据类型，第 5 次还能命中吗？',
  fusion:'三个运算放在同一段时，额外返回 u 会增加多少流量？如果已在乘法后切开呢？',
  passes:'先合并公共子表达式，再消除加零。为什么还剩两条相同的乘法？再做一次合并试试。',
  'compile-cost':'先看第 100 次和 101 次的差别，再在第 121 次增加一次编译开销。领先能一直保持吗？'
}
const s = ref()
function reset(){s.value={...defaults[id],history:[]}}
reset()
const trace=computed(()=>replayGuards(s.value.dynamic,s.value.mixed))
const selected=computed(()=>trace.value.rows[s.value.index])
const flow=computed(()=>fusion(s.value.elements,s.value.mul,s.value.add,s.value.extra))
const ir=computed(()=>rewrite(s.value.history,s.value.x))
const previous=computed(()=>rewrite(s.value.history.slice(0,-1),s.value.x))
const removed=computed(()=>previous.value.lines.filter(l=>!ir.value.lines.some(n=>l.name===n.name)).map(l=>'%'+l.name))
const changed=line=>previous.value.lines.find(l=>l.name===line.name)?.expr!==line.expr
const budget=computed(()=>compileCost(s.value))
const fmt=n=>n.toLocaleString('en-US',{maximumFractionDigits:6})
const mib=n=>fmt(n/1048576)+' MiB'
const ms=n=>fmt(n/1e6)
const count=n=>n ? fmt(n)+' 次' : '无'
const stats=computed(()=>{
  if(id==='guards')return [['输入次数','8 次'],['编译版本',trace.value.count+' 个'],['缓存命中',trace.value.hits+' 次']]
  if(id==='fusion')return [['执行段数',flow.value.rows.length+' 段'],['整数组读写',flow.value.reads+flow.value.writes+' 次'],['逻辑流量',mib(flow.value.bytes)]]
  if(id==='passes')return [['定义数量',ir.value.lines.length],['乘法次数',ir.value.productCount],['返回值',ir.value.output]]
  const b=budget.value
  return b ? [['首次领先',count(b.first)],['持续领先',count(b.lasting)],['当前累计',b.current.saving>0?'编译更快':b.current.saving===0?'持平':'直接更快']] : []
})
function download() {
  const a=document.createElement('a')
  a.href=URL.createObjectURL(new Blob([costCsv(budget.value.rows)],{type:'text/csv;charset=utf-8'}))
  a.download='compile-cost.csv'
  a.click()
  setTimeout(()=>URL.revokeObjectURL(a.href),1000)
}
</script>

<template>
  <section class="compiler" aria-label="AI 编译器实验">
    <div class="panel controls">
      <div class="line"><h2>实验参数</h2><button class="text-link" @click="reset"><RotateCcw :size="15"/>重置</button></div>
      <template v-if="id==='guards'">
        <label>批大小策略<select v-model="s.dynamic"><option :value="false">静态 · 精确匹配</option><option :value="true">动态 · 合并 B ≥ 2</option></select></label>
        <label>数据类型<select v-model="s.mixed"><option :value="false">全部 FP32</option><option :value="true">第 5、6 次改用 FP64</option></select></label>
        <label>观察第几次调用<b>{{s.index+1}} / 8</b><input type="range" min="1" max="8" :value="s.index+1" @input="s.index=$event.target.valueAsNumber-1"></label>
      </template>
      <template v-else-if="id==='fusion'">
        <label>FP32 元素数<select v-model.number="s.elements"><option v-for="n in [65536,262144,1048576,4194304]" :value="n" :key="n">{{fmt(n)}} · {{mib(n*4)}}</option></select></label>
        <label class="check"><input v-model="s.mul" type="checkbox">在乘法后切开</label>
        <label class="check"><input v-model="s.add" type="checkbox">在加法后切开</label>
        <label class="check"><input v-model="s.extra" type="checkbox">额外返回乘法结果 u</label>
        <button class="action" @click="s.mul=s.add=!(s.mul&&s.add)">{{s.mul&&s.add?'全部融合':'全部切开'}}</button>
      </template>
      <template v-else-if="id==='passes'">
        <label>整数输入 %x<select v-model.number="s.x"><option v-for="x in [-7,0,1,32768,46341,65536,2147483647,-2147483648]" :value="x" :key="x">{{x}}</option></select></label>
        <h3>单步执行</h3>
        <div class="choices">
          <button v-for="(label,key) in rules" :key="key" class="action" @click="s.history.push(key)">{{label}}<ChevronRight :size="16"/></button>
          <button class="text-link" :disabled="!s.history.length" @click="s.history.pop()"><Undo2 :size="15"/>撤销上一步</button>
        </div>
      </template>
      <template v-else>
        <label>直接执行 E（μs）<input v-model.number="s.eager" type="number" min="0.001" max="100000" step="0.001"></label>
        <label>编译后稳态 W（μs）<input v-model.number="s.warm" type="number" min="0.001" max="100000" step="0.001"></label>
        <label>每次额外开销 C（μs）<input v-model.number="s.extra" type="number" min="0" max="1000000000" step="1"></label>
        <label>计划调用次数 N<input v-model.number="s.calls" type="number" min="1" max="10000000" step="1"></label>
        <label class="check"><input type="checkbox" v-model="s.again">第 121 次再付一次 C</label>
        <button class="action" @click="s={...cpuSample}">载入第 84 课 CPU 记录</button>
      </template>
      <p class="note"><b>动手试试</b>{{hints[id]}}</p>
    </div>

    <div class="panel results-panel">
      <div class="compiler-stats" v-if="stats.length" aria-live="polite">
        <div v-for="[label,value] in stats" :key="label">{{label}}<strong>{{value}}</strong></div>
      </div>
      <template v-if="id==='guards'">
        <h2>哪次调用需要新版本？</h2>
        <p>输入都是连续的 B × 16 张量。选择下方一次调用，查看匹配的条件。</p>
        <div class="calls">
          <button v-for="(r,i) in trace.rows" :key="r.call" :aria-pressed="s.index===i" @click="s.index=i">
            <small>第 {{r.call}} 次</small><b>B = {{r.batch}}</b><small>{{r.dtype}}</small>
            <span :class="{hit:r.hit}">{{r.hit?'复用':'新建'}} G{{r.id}}</span>
          </button>
        </div>
        <div class="detail"><b>G{{selected.id}} · {{selected.guard}} · {{selected.dtype}}</b>
          <p>第 {{selected.call}} 次{{selected.hit?'复用第 '+selected.first+' 次生成的图':'没有可复用的图，生成新版本'}}。至此共编译 {{selected.count}} 个版本。</p>
        </div>
        <p>这里每次调用只有一张完整图，仅检查批大小和类型。真实的 TorchDynamo 还会检查步幅等条件，也可能遇到图中断或缓存上限。</p>
      </template>
      <template v-else-if="id==='fusion'">
        <h2>y = ReLU(x × 2 + 1)</h2>
        <p>u = x × 2，v = u + 1。每段只读一次输入，段内的临时标量随算随用。</p>
        <div class="segments">
          <div v-for="(row,i) in flow.rows" :key="row.input" class="segment">
            <small>第 {{i+1}} 段 · {{mib((1+row.outputs.length)*s.elements*4)}}</small>
            <div><span>读 {{row.input}}</span><b>{{row.ops.join(' → ')}}</b><span>写 {{row.outputs.join('、')}}</span></div>
          </div>
        </div>
        <div v-for="(n,i) in [6,flow.reads+flow.writes]" :key="i" class="meter">
          <div class="line">{{i?'当前方案':'全部切开'}}<b>{{mib(n*s.elements*4)}}</b></div>
          <div class="track"><div :style="{width:100*n/6+'%'}"></div></div>
        </div>
        <p class="note">共读 {{flow.reads}} 次、写 {{flow.writes}} 次。{{s.extra?(s.mul?'第一段已写出 u，直接作为额外输出。':'调用方还要 u，融合后仍须把它写出。'):'只返回最终结果 y。'}}这里只估算前向数组流量，实际内存流量还受缓存影响。</p>
      </template>
      <template v-else-if="id==='passes'">
        <h2>改写前后，结果变了吗？</h2>
        <p>每行定义一个 i32 值。这里省略方言前缀和类型，右边是本次输入下的值。高亮标出刚刚改写的操作数。</p>
        <div class="ir">
          <div v-for="l in ir.lines" :key="l.name" :class="{changed:changed(l)}"><code>{{l.expr}}</code><b>{{l.value}}</b></div>
          <div><code>return %out</code><b>{{ir.output}}</b></div>
        </div>
        <div class="detail" aria-live="polite">
          <b>{{s.history.length?'第 '+s.history.length+' 步 · '+rules[s.history.at(-1)]:'初始程序'}}</b>
          <p>{{!s.history.length?'选择一条规则，查看哪些定义会被删除。':removed.length?'删除了 '+removed.join('、')+'。':'本次没有符合条件的定义。'}}</p>
          <p v-if="s.history.length">{{s.history.map(k=>rules[k]).join(' → ')}}</p>
        </div>
        <p>按 32 位整数回绕计算，按有符号数显示，结果应始终等于 2 × x × x 的低 32 位。这里拆开三条规则，真实的 MLIR pass 可以同时执行多种改写。</p>
      </template>
      <template v-else-if="budget">
        <h2>累计执行时间</h2>
        <p>直接执行共耗时 N × E，编译版共耗时 N × W ＋ {{budget.current.charges}} × C。下表按纳秒计算，显示为毫秒。</p>
        <div class="timings">
          <div><span>调用次数</span><span>直接 / ms</span><span>编译 / ms</span></div>
          <div v-for="r in budget.rows" :key="r.n" :class="{changed:r.n===s.calls}">
            <span>{{fmt(r.n)}}</span><span>{{ms(r.eager)}}</span><span>{{ms(r.compiled)}}</span>
          </div>
        </div>
        <p class="note"><b>{{budget.current.saving===0?'两者耗时相同':(budget.current.saving>0?'编译版节省 ':'编译版多用 ')+ms(Math.abs(budget.current.saving))+' ms'}}</b>
          {{budget.first?'首次领先指累计时间第一次严格更短。持续领先指从该次起，后续每次累计时间都更短。':'稳态没有变快，在这个模型中无法获得累计优势。'}}
          {{s.again?'假定第 121 次起又产生一次等额开销，此后不再重编译。':'假定进程只编译一次，此后开销稳定。'}}
        </p>
        <button class="text-link" @click="download"><Download :size="16"/>导出关键点 CSV</button>
      </template>
      <p v-else role="alert">E 和 W 请输入 0.001 至 100,000 微秒，最多三位小数。C 为 0 至 10 亿的整数，N 为 1 至 1,000 万的整数。</p>
    </div>
  </section>
</template>

<style scoped>
.compiler {
  display:grid; grid-template-columns:minmax(266px,1fr) minmax(0,2.1fr); gap:22px; align-items:start;
  font-size:14px; color:var(--body); font-variant-numeric:tabular-nums; --info:#365aab; --sky:#edf3ff
}
.dark .compiler { --info:#b6cdff; --sky:#243453 }
.panel { padding:clamp(16px,2vw,26px); min-width:0; border:1px solid var(--border); border-radius:16px }
h2,h3,b { color:var(--ink) }
h2 { font-size:19px }
h3 { font-size:15px }
p { margin:12px 0; line-height:1.8 }
p:last-child { margin-bottom:0 }
.line,.action,.check { display:flex; align-items:center; gap:8px }
.line,.action { justify-content:space-between }
label { display:block; margin:17px 0; font-weight:500 }
label b { float:right }
input,select { display:block; accent-color:var(--accent); width:100%; margin:8px 0 0 }
input[type=checkbox] { width:17px; height:17px; margin:0; flex:none }
input[type=number],select,.action { padding:9px 10px; color:var(--ink); background:var(--wash); border:1px solid var(--border); border-radius:8px }
input[type=number],select { font-size:16px }
button:disabled { opacity:.5; cursor:default }
.choices,.calls,.compiler-stats,.segments { display:grid; gap:8px }
.choices { margin-top:12px }
.choices .text-link { margin-top:5px }
.action { width:100%; color:var(--accent); font-weight:550 }
.action:hover,.calls button:hover { border-color:var(--accent) }
.note,.detail { padding:14px; background:var(--wash); border-radius:10px; margin:18px 0 }
.note b,.detail b { display:block; color:var(--accent); margin-bottom:4px }
.detail { border-left:3px solid var(--accent) }
.detail p { margin:5px 0 0 }
.compiler-stats { grid-template-columns:repeat(3,minmax(0,1fr)); margin-bottom:22px }
.compiler-stats div { padding:12px; font-size:13px; background:var(--tint); border-radius:10px }
.compiler-stats strong { display:block; color:var(--accent); font-size:clamp(16px,1.4vw,20px); line-height:1.45; margin-top:5px; overflow-wrap:anywhere }
.calls { grid-template-columns:repeat(4,minmax(0,1fr)); margin:15px 0 }
.calls button { display:grid; gap:3px; justify-items:center; padding:11px 3px 6px; border:1px solid var(--border); border-radius:11px }
.calls button[aria-pressed=true] { border-color:var(--accent); box-shadow:inset 0 0 0 1px var(--accent) }
.calls small,.segment small { font-size:13px; color:var(--muted) }
.calls b { font:600 16px/1.5 var(--mono) }
.calls span { font-size:13px; font-weight:550; background:var(--sky); color:var(--info); padding:5px; border-radius:6px; width:94%; margin-top:5px }
.calls .hit,.changed { color:var(--accent); background:var(--tint) }
.segment { padding:12px; border-radius:10px; border:1px solid var(--border) }
.segment>div { margin-top:8px; display:grid; grid-template-columns:1fr 2fr 1fr; gap:10px; text-align:center; align-items:center }
.segment span { background:var(--sky); color:var(--info); padding:6px 0; border-radius:6px }
.segment b { padding:6px; border-radius:6px; background:var(--tint); color:var(--accent) }
.meter { margin-top:16px }
.track { height:10px; border-radius:5px; background:var(--wash); margin-top:6px; overflow:hidden }
.track div { height:100%; background:var(--info) }
.meter+.meter .track div { background:var(--accent) }
.ir,.timings { overflow:hidden; border-radius:10px; border:1px solid var(--border) }
.ir>div,.timings>div { padding:12px; display:grid; gap:8px; align-items:center }
.ir>div { grid-template-columns:minmax(0,1fr) auto; font-family:var(--mono) }
.ir code { font:inherit; overflow-wrap:anywhere }
.ir>div:last-child,.timings>div:first-child { background:var(--wash); font-weight:600; color:var(--ink) }
.ir>div+div,.timings>div+div { border-top:1px solid var(--border) }
.timings>div { grid-template-columns:.8fr 1fr 1fr; text-align:right; overflow-wrap:anywhere }
.timings span:first-child { text-align:left }
.timings .changed { font-weight:600 }
@media(max-width:820px) {
  .compiler { grid-template-columns:minmax(0,1fr); gap:16px }
}
@media(max-width:520px) {
  .calls { grid-template-columns:repeat(2,minmax(0,1fr)); gap:6px }
  .compiler-stats { gap:4px }
  .compiler-stats div { padding:10px 6px; font-size:12px }
  .compiler-stats strong { font-size:14px }
  .segment>div { font-size:12px; gap:4px }
  .ir>div,.timings>div { padding:10px 6px; font-size:12px; gap:5px }
}
</style>
