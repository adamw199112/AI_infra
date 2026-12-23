<script setup>
import { ref, computed } from 'vue'
import { RotateCcw, Download } from '@lucide/vue'
import { kernels, transpose, grouped, trace, overlap, bucketCsv } from '../performance.mjs'

const {id} = defineProps({id:{type:String,required:true}})
const defaults = {
  transpose:{pitch:32,last:false,lane:0},
  grouped:{group:2,start:0,size:4},
  'critical-path':{variant:2,submit:120,parallel:240},
  overlap:{bucket:2,latency:200,lag:0}
}
const hints = {
  transpose:'从分块 32 切到填充 33。全局写入没有变化，为什么同一个 Bank 的压力变小了？',
  grouped:'比较开头四块，再把窗口移到编号 16。最后一组还剩几行？',
  'critical-path':'让并行分支从 240 缩短到 100 微秒，转置节省的时间有多少体现在整步上？',
  overlap:'把每桶启动开销调到 800 微秒。每份梯度都立即通信，是否还能最早结束？'
}
const s = ref({...defaults[id]})
const reset = ()=>{s.value={...defaults[id]}}
const warp = computed(()=>transpose(s.value.pitch,s.value.last))
const lane = computed(()=>warp.value.lanes[s.value.lane])
const grids = computed(()=>[1,s.value.group].map(g=>grouped(g,s.value.start,s.value.size)))
const paths = computed(()=>trace(s.value.submit,s.value.parallel))
const path = computed(()=>paths.value[s.value.variant])
const runs = computed(()=>[1,2,3,6].map(b=>overlap(b,s.value.latency,s.value.lag)))
const run = computed(()=>runs.value.find(r=>r.bucket===s.value.bucket))
const ms = us=>Number((us/1000).toFixed(2))+' ms'
const us = t=>t+' µs'
const metrics = computed(()=>{
  if(id==='transpose') return [['写入线程',warp.value.count+' / 32'],['写入扇区',warp.value.sectors+' 个'],['Bank 峰值',s.value.pitch?warp.value.conflict+' 个字':'未使用']]
  if(id==='grouped') return [['行优先输入',grids.value[0].blocks+' 块'],['分组输入',grids.value[1].blocks+' 块'],['分组足迹',grids.value[1].blocks*4+' KiB']]
  if(id==='critical-path') return [['转置耗时',us(path.value.duration)],['整步耗时',us(path.value.step)],['整步节省',us(path.value.saved)]]
  return [['通信合计',ms(run.value.communication)],['暴露尾部',ms(run.value.tail)],['总耗时',ms(run.value.step)]]
})
const horizon = computed(()=>id==='overlap'?run.value.step:paths.value[0].step)
function bar(start,end) {
  return {left:start/horizon.value*100+'%',width:(end-start)/horizon.value*100+'%'}
}
function download(){
  const link=document.createElement('a')
  link.href=URL.createObjectURL(new Blob([bucketCsv(run.value.rows)],{type:'text/csv;charset=utf-8'}))
  link.download=`overlap-${s.value.bucket}-${s.value.latency}-${s.value.lag}.csv`
  link.click()
  setTimeout(()=>URL.revokeObjectURL(link.href),1000)
}
</script>

<template>
  <section class="perf" aria-label="性能工程实验">
    <div class="panel controls">
      <div class="line"><h2>实验参数</h2><button class="text-link" @click="reset"><RotateCcw :size="15"/>重置</button></div>
      <template v-if="id==='transpose'">
        <label>转置内核<select v-model.number="s.pitch"><option v-for="k in kernels" :key="k.pitch" :value="k.pitch">{{k.name}}</option></select></label>
        <label>输入块位置<select v-model="s.last"><option :value="false">左上角完整块</option><option :value="true">左下角尾块</option></select></label>
        <label>线程编号<b>{{s.lane}}</b><input type="range" min="0" max="31" v-model.number="s.lane"></label>
      </template>
      <template v-else-if="id==='grouped'">
        <label>每组行数<select v-model.number="s.group"><option v-for="g in [1,2,3,4,5]" :key="g" :value="g">{{g}} 行</option></select></label>
        <label>观察窗口<select v-model.number="s.size" @change="s.start=Math.min(s.start,20-s.size)"><option v-for="n in [1,2,4,8]" :key="n" :value="n">{{n}} 个程序</option></select></label>
        <label>起始编号<b>{{s.start}}</b><input type="range" min="0" :max="20-s.size" v-model.number="s.start"></label>
      </template>
      <template v-else-if="id==='critical-path'">
        <label>转置内核<select v-model.number="s.variant"><option v-for="(k,i) in kernels" :key="k.pitch" :value="i">{{k.name}}</option></select></label>
        <label>提交时刻<b>{{us(s.submit)}}</b><input type="range" min="0" max="300" step="10" v-model.number="s.submit"></label>
        <label>并行分支耗时<b>{{us(s.parallel)}}</b><input type="range" min="0" max="400" step="10" v-model.number="s.parallel"></label>
      </template>
      <template v-else>
        <label>每桶梯度数<select v-model.number="s.bucket"><option v-for="n in [1,2,3,6]" :key="n" :value="n">{{n}} 份 · {{n*4}} MiB</option></select></label>
        <label>每桶启动开销<b>{{us(s.latency)}}</b><input type="range" min="0" max="2000" step="100" v-model.number="s.latency"></label>
        <label>慢进程启动时差<b>{{us(s.lag)}}</b><input type="range" min="0" max="3000" step="100" v-model.number="s.lag"></label>
        <button class="text-link" @click="download"><Download :size="16"/>导出通信 CSV</button>
      </template>
      <p class="note"><b>动手试试</b>{{hints[id]}}</p>
    </div>
    <div class="panel output-panel">
      <div class="perf-stats" aria-live="polite"><div v-for="[label,value] in metrics" :key="label">{{label}}<strong>{{value}}</strong></div></div>
      <template v-if="id==='transpose'">
        <h2>第一个 Warp 的写回地址</h2>
        <p>每格是一个线程，数字是它写入的 32 B 扇区编号。点选任意格，查看同一扇区的线程。横线表示越界后跳过。</p>
        <div class="lanes">
          <button v-for="l in warp.lanes" :key="l.lane" :class="{related:l.active&&lane.active&&l.sector===lane.sector}" :aria-pressed="s.lane===l.lane" @click="s.lane=l.lane" :aria-label="'线程 '+l.lane+(l.active?'，扇区 '+l.sector:'，跳过')">{{l.active?l.sector:'–'}}</button>
        </div>
        <p class="note">线程 {{s.lane}}<template v-if="lane.active"> 把输入 [{{lane.r}}, {{lane.c}}] 写入输出 [{{lane.c}}, {{lane.r}}]，字节偏移为 {{lane.word*4}}。这一条写指令有效数据占所覆盖扇区的 {{100*warp.useful}}%。</template><template v-else> 对应的输入行号 {{lane.r}} 已超出 0–999，不读共享内存，也不写输出。</template></p>
        <template v-if="s.pitch">
          <div class="line"><h3>共享内存读取</h3><span>上行是 Bank 编号，下行是读取的不同字数</span></div>
          <div class="banks" aria-label="按 Bank 0 到 31 排列"><div v-for="(n,i) in warp.banks" :key="i" :class="{related:n,chosen:lane.active&&lane.bank===i}"><small>{{i}}</small>{{n}}</div></div>
          <p v-if="lane.active">线程 {{s.lane}} 读取共享数组 [{{s.lane}}, 0]，字偏移 {{s.lane}} × {{s.pitch}}，落在 Bank {{lane.bank}}。</p>
        </template>
        <p>输入为 1000 × 1024 的 FP32 矩阵。每块 32 × 8 个线程，处理 32 × 32 个元素。只观察第一个 Warp 的第一条输出写指令。两种写法分配给线程的元素不同，尾块尤其明显。这里没有模拟缓存或 DRAM 流量。</p>
      </template>
      <template v-else-if="id==='grouped'">
        <h2>哪些输出块会用到同一份输入？</h2>
        <p>格子里的数字为程序编号。绿色标出第 {{s.start}}–{{s.start+s.size-1}} 号程序。点击某格从该编号开始，靠近末尾时窗口自动向前补齐。</p>
        <div class="grids">
          <section v-for="(grid,i) in grids" :key="i">
            <div class="line"><h3>{{i?'分组遍历':'行优先'}}</h3><span>{{grid.blocks*4}} KiB</span></div>
            <div class="matrix">
              <span></span><span v-for="c in 4" :key="c" :class="{source:grid.cols.includes(c-1)}">B{{c-1}}</span>
              <template v-for="t in grid.grid" :key="t.pid">
                <span v-if="!t.col" :class="{source:grid.rows.includes(t.row)}">A{{t.row}}</span>
                <button :aria-pressed="t.active" :aria-label="'程序 '+t.pid+'，第 '+t.row+' 行第 '+t.col+' 列'" @click="s.start=Math.min(t.pid,20-s.size)">{{t.pid}}</button>
              </template>
            </div>
            <p>输入块合计 {{grid.rows.length}} A + {{grid.cols.length}} B = {{grid.blocks}} 块</p>
          </section>
        </div>
        <p class="note">分组顺序（行，列）<br>{{grids[1].selected.map(t=>'('+t.row+', '+t.col+')').join(' → ')}}</p>
        <p>输出有 5 × 4 块，每块 64 × 64。固定一个长度 32 的 K 切片，FP16 的 A 块与 B 块各占 4 KiB。相同行只计一次 A，相同列只计一次 B。这里展示逻辑输入足迹，不能由编号推断真实发射顺序或 L2 命中率。</p>
      </template>
      <template v-else-if="id==='critical-path'">
        <h2>最后到达汇合点的是谁？</h2>
        <p>主分支先准备 80 µs，再等转置提交。两条分支都结束后，收尾再用 20 µs。虚线标出转置提交时刻。</p>
        <div class="legend"><span>准备与收尾</span><span>转置</span><span>并行任务</span></div>
        <div class="timeline">
          <div v-for="branch in ['主分支','并行分支','收尾']" :key="branch" class="strip">
            {{branch}}
            <div><i class="mark-time" :style="bar(s.submit,s.submit)"/>
              <template v-if="branch==='主分支'"><i :style="bar(0,80)"/><i class="blue" :style="bar(path.start,path.finish)"/></template>
              <i v-else-if="branch==='并行分支'" class="orange" :style="bar(0,s.parallel)"/>
              <i v-else :style="bar(path.join,path.step)"/>
            </div>
          </div>
          <div class="axis"><span>0</span><span>{{us(horizon/2)}}</span><span>{{us(horizon)}}</span></div>
        </div>
        <p class="note">转置在 {{us(path.start)}} 开始，{{us(path.finish)}} 结束。{{path.wait?'再等并行分支 '+us(path.wait)+'。':path.finish===s.parallel?'两条分支同时结束。':'并行分支要等转置 '+us(path.finish-s.parallel)+'。'}}从 {{us(path.join)}} 开始收尾。</p>
        <div class="compare"><span>内核</span><span>转置</span><span>整步</span><span>节省</span></div>
        <button v-for="(p,i) in paths" :key="p.pitch" class="compare" :aria-pressed="s.variant===i" @click="s.variant=i"><b>{{p.name}}</b><span>{{us(p.duration)}}</span><span>{{us(p.step)}}</span><span>{{us(p.saved)}}</span></button>
        <p>以相同条件下的朴素转置为基准。此处为合成时间线，假设两条分支可完全并行，互不争用设备资源。第 62 课的单流程序用于单独测量内核。</p>
      </template>
      <template v-else>
        <h2>反向计算能覆盖多少通信？</h2>
        <p>两条计算流各产生 6 份梯度。通信按桶号依次执行，虚线标出慢进程完成反向的时刻。点击下方任一行切换分桶方案。</p>
        <div class="timeline">
          <div v-for="(name,i) in ['本地反向','慢端反向','通信流']" :key="name" class="strip">
            {{name}}
            <div><i class="mark-time" :style="bar(run.backward,run.backward)"/>
              <template v-if="i<2"><i v-for="n in 6" :key="n" :style="bar((n-1)*1000+i*s.lag,n*1000+i*s.lag)">{{n}}</i></template>
              <template v-else><i class="blue" v-for="r in run.rows" :key="r.bucket" :style="bar(r.start,r.end)">{{r.bucket}}</i></template>
            </div>
          </div>
          <div class="axis"><span>0</span><span>{{ms(horizon/2)}}</span><span>{{ms(horizon)}}</span></div>
        </div>
        <p class="note">首桶在 {{ms(run.rows[0].ready)}} 就绪。末桶就绪后排队 {{ms(run.rows.at(-1).start-run.rows.at(-1).ready)}}，到 {{ms(run.step)}} 通信结束。慢端已在 {{ms(run.backward)}} 完成反向，最后还要等 {{ms(run.tail)}}。</p>
        <div class="compare"><span>每桶</span><span>通信合计</span><span>暴露尾部</span><span>总耗时</span></div>
        <button v-for="r in runs" :key="r.bucket" class="compare" :aria-pressed="s.bucket===r.bucket" @click="s.bucket=r.bucket"><b>{{r.bucket}} 份</b><span>{{ms(r.communication)}}</span><span>{{ms(r.tail)}}</span><span>{{ms(r.step)}}</span></button>
        <p>教学模型假设每份梯度 4 MiB，计算 1 ms，传输 600 µs。每桶另付一次启动开销。总耗时从本地反向开始计到最后一桶通信结束，未计前向和优化器。导出的时间单位为微秒。</p>
      </template>
    </div>
  </section>
</template>
<style scoped>
.perf { display:grid; grid-template-columns:minmax(260px,1fr) minmax(0,2.05fr); gap:22px; align-items:start; color:var(--body); font-size:14px; font-variant-numeric:tabular-nums }
.panel { padding:clamp(16px,2vw,26px); min-width:0; border-radius:16px; border:1px solid var(--border) }
.line,.legend,.axis { display:flex; align-items:center; justify-content:space-between; flex-wrap:wrap; gap:8px; font-size:13px }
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
.perf-stats,.grids,.matrix,.lanes,.banks,.compare { display:grid; gap:8px }
.perf-stats { grid-template-columns:repeat(3,minmax(0,1fr)); margin-bottom:22px }
.perf-stats div { background:var(--tint); border-radius:10px; padding:12px; font-size:13px }
.perf-stats strong { display:block; font-size:clamp(16px,1.5vw,21px); margin-top:4px; line-height:1.45; color:var(--accent) }
.lanes,.banks { grid-template-columns:repeat(8,minmax(0,1fr)); gap:5px; margin:14px 0 }
.lanes button,.matrix button,.banks div { font-size:13px; padding:8px 0; background:var(--wash); color:var(--ink); text-align:center; border:1px solid var(--border); border-radius:6px }
.banks { grid-template-columns:repeat(16,minmax(0,1fr)); gap:3px }
.banks div { padding:4px 0 }
.banks small { display:block; font-size:11px; color:var(--muted) }
.grids { grid-template-columns:repeat(2,minmax(0,1fr)); gap:22px; margin-top:22px }
.matrix { grid-template-columns:repeat(5,minmax(0,1fr)); align-items:center; text-align:center; margin-top:12px; font-size:13px; gap:5px }
.matrix span { border-radius:5px; padding:4px 0 }
.matrix .source { color:#3953ac; background:#e7edff; font-weight:600 }
.dark .source { color:#bac9ff; background:#273755 }
.lanes .related,.banks .related,button.compare[aria-pressed=true] { background:var(--tint); color:var(--accent); border-color:var(--accent); font-weight:600 }
.lanes button[aria-pressed=true],.matrix button[aria-pressed=true],.banks .chosen { background:var(--solid); color:white; border-color:var(--solid); font-weight:600 }
.banks .chosen small { color:white }
.compare { grid-template-columns:1fr 1fr 1fr 1fr; width:100%; align-items:center; text-align:right; font-size:14px; border:1px solid transparent; padding:10px; border-radius:8px }
.compare :first-child { text-align:left }
div.compare { font-size:13px; color:var(--muted) }
button:hover { border-color:var(--accent) }
.legend { justify-content:flex-start; gap:8px 16px }
.legend span { display:flex; align-items:center; gap:6px }
.legend span:before { content:''; width:10px; height:10px; border-radius:3px; background:var(--solid) }
.timeline { margin:24px 0 14px; font-size:13px; --offset:72px }
.strip { display:grid; grid-template-columns:var(--offset) 1fr; align-items:center; margin-bottom:10px }
.strip div { height:32px; position:relative; border-radius:5px; background:var(--wash) }
.strip i { display:block; position:absolute; height:100%; background:var(--solid); border-radius:4px; box-shadow:inset 0 0 0 1px var(--paper); color:white; line-height:32px; font-size:12px; font-style:normal; text-align:center }
.strip .blue,.legend span:nth-child(2):before { background:#496ac7 }
.strip .orange,.legend span:nth-child(3):before { background:#ce7728 }
.strip .mark-time { top:-6px; height:44px; border-left:1px dashed var(--ink); background:none; z-index:1; box-shadow:none; border-radius:0 }
.axis { margin-left:var(--offset); color:var(--muted); font-size:12px }
@media(max-width:850px) {
  .perf { grid-template-columns:1fr; gap:16px }
  .controls { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:16px }
  .controls :is(.line,p,button) { grid-column:1/-1 }
  .controls :is(label,p) { margin:0 }
}
@media(max-width:580px) {
  .controls,.grids { grid-template-columns:1fr }
  .grids { gap:16px }
  .output-panel { padding:14px }
  .perf-stats { gap:5px }
  .perf-stats div { font-size:12px; padding:9px 6px }
  .perf-stats strong { font-size:15px }
  .banks { grid-template-columns:repeat(8,minmax(0,1fr)) }
  .lanes { gap:3px }
  .lanes button { font-size:11px }
  .timeline { --offset:58px; font-size:12px }
  .axis { font-size:11px }
  .compare,div.compare { gap:3px; padding:10px 4px; font-size:12px }
  .strip i { font-size:10px }
  .legend { font-size:12px }
  h2 { font-size:17px }
}
@media(max-width:380px) {
  .perf-stats strong { font-size:13px }
  .compare,div.compare { font-size:11px }
  .lanes button { font-size:10px }
}
</style>
