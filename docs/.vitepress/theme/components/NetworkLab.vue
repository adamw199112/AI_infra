<script setup>
import { computed, ref } from 'vue'
import { RotateCcw, Download, ArrowRight } from '@lucide/vue'
import { incast, pipeline, ringLoad, timeline, arrivalCsv } from '../network.mjs'
import trace from '../gloo-trace.json'

const {id} = defineProps({id:{type:String,required:true}})
const defaults={
  incast:{senders:4,port:200,duration:8,capacity:256},
  gdr:{chunks:4,direct:20,index:1},
  rails:{order:'contiguous',mib:64,port:200,edge:3},
  arrival:{bytes:4096,late:1,round:1}
}
const hints={
  incast:'把突发延长到 12 μs，再把缓存从 256 kB 调到 512 kB。哪些字节不再被丢弃？排空需要多久？',
  gdr:'把直达路径降到 12 GB/s，试试 1 块和 4 块。哪种路径先完成？继续增加块数，中转还能一直变快吗？',
  rails:'固定消息大小和出口带宽，把环从连续排列改成交错排列。主机 A 需要发到主机 B 的字节变成了几倍？',
  arrival:'保持 4 KiB，比较不加延迟和 Rank 1 晚进 5 ms 的记录。哪个进程在 AllReduce 里停留得更久？'
}
const s=ref({...defaults[id]})
const reset=()=>{s.value={...defaults[id]}}
const fmt=n=>n.toLocaleString('en-US',{maximumFractionDigits:3})
const us=ns=>fmt(ns/1000)+' μs'
const percent=(n,d)=>100*n/d+'%'
const q=computed(()=>incast(s.value.senders,s.value.port,s.value.duration,s.value.capacity))
const qX=t=>100*t/q.value.end
const qY=kb=>100*(1-kb/s.value.capacity)
const curve=computed(()=>q.value.points.map(p=>qX(p.t)+','+qY(p.kb)).join(' '))
const plan=computed(()=>pipeline(s.value.chunks,s.value.direct))
const lanes=computed(()=>[...plan.value.host.lanes,...plan.value.direct.lanes])
const total=computed(()=>Math.max(plan.value.host.total,plan.value.direct.total))
const ring=computed(()=>ringLoad(s.value.order,s.value.mib,s.value.port))
const chosen=computed(()=>ring.value.edges[s.value.edge])
const orderNames={contiguous:'连续排列',pairs:'两两成组',striped:'交错排列'}
const machine=r=>r<4?'A':'B'
const circle=i=>[136+100*Math.sin(i*Math.PI/4),136-100*Math.cos(i*Math.PI/4)]
const middle=(a,b,t)=>a.map((n,i)=>n*(1-t)+b[i]*t)
const arcs=computed(()=>ring.value.edges.map((edge,i)=>{
  const a=circle(i), b=circle((i+1)%8)
  const angle=Math.atan2(b[1]-a[1],b[0]-a[0])*180/Math.PI
  return {...edge,a,seg:'M'+middle(a,b,.26).join(' ')+' L'+middle(a,b,.68).join(' '),
    arrow:'translate('+middle(a,b,.74).join(' ')+') rotate('+angle+')'}
}))
const groups=computed(()=>trace.groups.filter(g=>g.bytes===s.value.bytes).map(g=>({late:g.late,...timeline(g)})))
const selected=computed(()=>groups.value.find(g=>g.late===s.value.late))
const row=computed(()=>selected.value.rows[s.value.round-1])
const spans=computed(()=>[[row.value.a,row.value.b],[row.value.c,row.value.d]])
const summary=computed(()=>{
  if(id==='incast')return [['峰值队列',fmt(q.value.peak)+' kB'],['累计丢弃',fmt(q.value.lost)+' kB'],['额外排空',fmt(q.value.drain)+' μs']]
  if(id==='gdr')return [['主机中转',fmt(plan.value.host.total)+' μs'],['显存直传',fmt(plan.value.direct.total)+' μs'],['先完成',plan.value.host.total<plan.value.direct.total?'中转':'直传']]
  if(id==='rails')return [['跨机边',ring.value.cross+' 条'],['单机发出',fmt(ring.value.perNode)+' MiB'],['出口耗时下界',fmt(ring.value.boundMs)+' ms']]
  return [['到达差',us(row.value.gap)],['最后进入至返回',us(row.value.tail)],['通信窗口',us(row.value.window)]]
})
function download(){
  const link=document.createElement('a')
  link.href=URL.createObjectURL(new Blob([arrivalCsv(selected.value.rows)],{type:'text/csv;charset=utf-8'}))
  link.download='gloo-'+s.value.bytes+'-'+(s.value.late<0?'baseline':'delay'+s.value.late)+'.csv'
  link.click()
  setTimeout(()=>URL.revokeObjectURL(link.href),1000)
}
</script>

<template>
  <section class="network" aria-label="集群网络实验">
    <div class="panel controls">
      <div class="line"><h2>实验参数</h2><button class="text-link" @click="reset"><RotateCcw :size="15"/>重置</button></div>
      <template v-if="id==='incast'">
        <label>同时发送的主机<b>{{s.senders}} 台</b><input type="range" v-model.number="s.senders" min="1" max="8"></label>
        <label>突发持续时间<b>{{s.duration}} μs</b><input type="range" v-model.number="s.duration" min="1" max="16"></label>
        <label>队列容量<select v-model.number="s.capacity"><option v-for="n in [64,128,256,512]" :key="n" :value="n">{{n}} kB</option></select></label>
      </template>
      <template v-if="id==='rails'">
        <label>进程环顺序<select v-model="s.order"><option v-for="(name,key) in orderNames" :key="key" :value="key">{{name}}</option></select></label>
        <label>每个进程的张量<select v-model.number="s.mib"><option v-for="n in [8,32,64,128,256]" :key="n" :value="n">{{n}} MiB</option></select></label>
      </template>
      <label v-if="id==='incast'||id==='rails'">出口带宽<select v-model.number="s.port"><option v-for="n in [100,200,400]" :key="n" :value="n">{{n}} Gbit/s</option></select></label>
      <template v-if="id==='gdr'">
        <label>消息分块数<select v-model.number="s.chunks" @change="s.index=Math.min(s.index,s.chunks)"><option v-for="n in [1,2,4,8,16,32,64]" :key="n" :value="n">{{n}} 块 · 每块 {{16/n}} MB</option></select></label>
        <label>直达路径速率<select v-model.number="s.direct"><option :value="20">20 GB/s</option><option :value="12">12 GB/s</option></select></label>
        <label>跟踪分块<b>第 {{s.index}} 块</b><input type="range" v-model.number="s.index" min="1" :max="s.chunks" :disabled="s.chunks===1"></label>
      </template>
      <template v-if="id==='arrival'">
        <label>消息大小<select v-model.number="s.bytes"><option :value="4096">4 KiB</option><option :value="262144">256 KiB</option><option :value="4194304">4 MiB</option></select></label>
        <label>进入前的延迟<select v-model.number="s.late"><option :value="-1">不加延迟</option><option :value="0">Rank 0 晚进 5 ms</option><option :value="1">Rank 1 晚进 5 ms</option></select></label>
        <label>实测轮次<b>{{s.round}} / {{trace.rounds}}</b><input type="range" v-model.number="s.round" min="1" :max="trace.rounds"></label>
        <button class="text-link" @click="download"><Download :size="16"/>导出本组 CSV</button>
      </template>
      <p class="note"><b>动手试试</b>{{hints[id]}}</p>
    </div>
    <div class="panel result">
      <div class="net-stats" aria-live="polite"><div v-for="[label,value] in summary" :key="label">{{label}}<strong>{{value}}</strong></div></div>
      <template v-if="id==='incast'">
        <h2>交换机出口的队列有多长？</h2>
        <p>每台主机发送 100 Gbit/s。突发期间每微秒共到达 {{q.input}} kB，出口最多送走 {{q.service}} kB。</p>
        <div class="plot">
          <div class="line"><b>队列占用 · kB</b><span>上限 {{s.capacity}}</span></div>
          <div class="graph" role="img" :aria-label="'队列峰值 '+q.peak+' kB，在 '+fmt(q.end)+' 微秒排空'">
            <svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">
              <polygon :points="curve+' 100,100 0,100'" fill="var(--accent)" fill-opacity=".12"/>
              <polyline :points="curve" stroke="var(--accent)" stroke-width="3" vector-effect="non-scaling-stroke" fill="none"/>
              <line v-if="q.lost" :x1="qX(q.full)" :x2="qX(s.duration)" y1="0" y2="0" stroke="var(--warm)" stroke-width="4" vector-effect="non-scaling-stroke"/>
            </svg>
            <div v-if="s.capacity>=128" class="reference" :style="{top:qY(128)+'%'}"></div>
            <div class="cut" :style="{left:qX(s.duration)+'%'}"></div>
            <span class="dot" :style="{left:qX(s.duration)+'%',top:qY(q.peak)+'%'}"></span>
          </div>
          <div class="line"><span>0 μs</span><b>{{s.duration}} μs 停发</b><span>{{fmt(q.end)}} μs</span></div>
        </div>
        <div class="legend"><span v-if="s.capacity>=128" class="blue">128 kB 参考线</span><span>突发结束</span><span v-if="q.lost" class="orange">满队列丢弃</span></div>
        <p class="note">{{q.mark!==null?'首次达到 128 kB 的时刻约为 '+fmt(q.mark)+' μs。':s.capacity<128?'队列容量低于参考线。':'未达到 128 kB。'}}{{q.lost?'约在 '+fmt(q.full)+' μs 填满，超出的流量被丢弃。':'本次没有丢弃。'}}突发停止后，队列以每微秒 {{q.service}} kB 的速率排空。</p>
        <p>按连续流量估算，初始队列为空。参考线只标示位置，实验未模拟报文粒度、ECN 降速或 PFC 暂停。</p>
      </template>
      <template v-else-if="id==='gdr'">
        <h2>同一条 16 MB 消息的两种走法</h2>
        <p>上方三行是依次经过的中转阶段，最后一行是独立对照的直传路径。高亮第 {{s.index}} 块，各行共用时间轴。</p>
        <div class="gantt">
          <div class="line"><span>0 μs</span><span>{{fmt(total)}} μs</span></div>
          <div v-for="lane in lanes" :key="lane.stage" class="lane">
            <div class="line"><b>{{lane.stage}}</b><span>{{fmt(lane.blocks[s.index-1].start)}} – {{fmt(lane.blocks[s.index-1].end)}} μs</span></div>
            <div class="track"><i v-for="(block,j) in lane.blocks" :key="j" :class="{focus:j+1===s.index}" :style="{left:percent(block.start,total),width:percent(lane.duration,total)}"></i></div>
          </div>
        </div>
        <p class="note">中转用两段 25 GB/s 的主机拷贝和一段 20 GB/s 的网络传输。每段每块固定多用 2 μs，资源各自串行，不同资源可并行。两种方案相差 {{fmt(Math.abs(plan.host.total-plan.direct.total))}} μs。</p>
        <p>D2H 从设备复制到主机，NET 经过网络，H2D 从主机复制到设备。GDR 指显存直传。模型假设已完成注册、缓冲区足够，速率均为教学设定。</p>
      </template>
      <template v-else-if="id==='rails'">
        <h2>哪些边要走出主机？</h2>
        <p>顺时针看一条有向环。Rank 0–3 在主机 A，4–7 在主机 B。选择一条边，核对发送方和接收方的位置。</p>
        <div class="ring-view">
          <svg class="ring" viewBox="0 0 272 272" role="img" :aria-label="'进程顺序 '+ring.ranks.join(' 到 ')+' 再回到 0'">
            <g v-for="(arc,i) in arcs" :key="arc.from" :class="{other:arc.from>=4}">
              <g :class="['arc',{cross:arc.cross,selected:i===s.edge}]">
                <path :d="arc.seg" fill="none" stroke="currentColor"/>
                <path d="M0 0L-9 -5V5Z" :transform="arc.arrow" fill="currentColor"/>
              </g>
              <circle :cx="arc.a[0]" :cy="arc.a[1]" r="18"/>
              <text :x="arc.a[0]" :y="arc.a[1]+5" text-anchor="middle">{{arc.from}}</text>
            </g>
            <text x="136" y="132" text-anchor="middle">{{fmt(ring.edgeMiB)}} MiB</text>
            <text x="136" y="152" class="sub" text-anchor="middle">每条边</text>
          </svg>
          <div class="edge-list">
            <button v-for="(edge,i) in ring.edges" :key="edge.from" :aria-pressed="s.edge===i" :aria-label="'从 Rank '+edge.from+' 到 Rank '+edge.to" @click="s.edge=i">
              <b>{{edge.from}}</b><ArrowRight :size="14"/><b>{{edge.to}}</b><small :class="{orange:edge.cross}">{{edge.cross?'跨机':'机内'}}</small>
            </button>
          </div>
        </div>
        <div class="legend"><span>主机 A</span><span class="blue">主机 B</span><span class="orange">跨机边</span></div>
        <p class="note">Rank {{chosen.from}}（{{machine(chosen.from)}}）发往 Rank {{chosen.to}}（{{machine(chosen.to)}}），{{chosen.cross?'计入发送主机的出口字节。':'不经过跨机出口。'}}两台主机各有 {{ring.cross/2}} 条外发边，每台累计发出 {{ring.cross/2}} × {{fmt(ring.edgeMiB)}} = {{fmt(ring.perNode)}} MiB。</p>
        <p>假设两个节点的收发可同时进行，各有一个 {{s.port}} Gbit/s 全双工端口。下界只计单向出口字节。真实 NCCL 还会选择算法、通道和物理路径。</p>
      </template>
      <template v-else>
        <h2>第 {{s.round}} 轮 · 谁先进入 AllReduce？</h2>
        <p>从第一个进程进入时开始计时。每条色带覆盖各自的同步调用，竖线表示最后一个进程进入的时刻。</p>
        <div class="gantt">
          <div class="line"><span>0 μs</span><span>{{us(row.window)}}</span></div>
          <div v-for="([start,end],i) in spans" :key="i" class="rank">
            <div class="line"><b>Rank {{i}}</b><span>调用用时 {{us(end-start)}}</span></div>
            <div class="track"><i :style="{left:percent(start,row.window),width:percent(end-start,row.window)}"></i><span class="cut" :style="{left:percent(row.gap,row.window)}"></span></div>
          </div>
        </div>
        <h3>同一消息大小 · 各组 15 轮中位数（μs）</h3>
        <div class="compare">
          <div><span>晚进入</span><span>到达差</span><span>进入后</span><span>窗口</span></div>
          <button v-for="g in groups" :key="g.late" :aria-pressed="s.late===g.late" @click="s.late=g.late">
            <span>{{g.late<0?'无延迟':'Rank '+g.late}}</span><span>{{fmt(g.gap/1000)}}</span><span>{{fmt(g.tail/1000)}}</span><span>{{fmt(g.window/1000)}}</span>
          </button>
        </div>
        <p class="note">点表格切换组别。单轮窗口等于到达差加上最后进入至最后返回的时间。三列分别取中位数，前两列相加可能与第三列不同。</p>
        <p>本机双进程 CPU 记录，PyTorch {{trace.torch}}，Gloo 回环接口。延迟在进入前注入。所有时长均包含主机调度的影响，不能据此推断多机链路带宽。</p>
      </template>
    </div>
  </section>
</template>
<style scoped>
.network {
  display:grid; grid-template-columns:minmax(262px,1fr) minmax(0,2.1fr); gap:22px; align-items:start;
  color:var(--body); font-size:14px; font-variant-numeric:tabular-nums;
  --info:#375bb3; --sky:#e5eeff; --warm:#b24c18; --grid:color-mix(in srgb,var(--muted) 16%,transparent)
}
.dark .network { --info:#a9c5ff; --sky:#263653; --warm:#ffb77c }
.panel { border-radius:16px; border:1px solid var(--border); padding:clamp(16px,2vw,26px); min-width:0 }
h2,h3,b { color:var(--ink) }
h2 { font-size:19px }
h3 { font-size:15px; margin:20px 0 12px }
p { margin:13px 0; line-height:1.8 }
p:last-child { margin-bottom:0 }
label { display:block; font-weight:500; margin:20px 0 }
label b { float:right }
input,select { width:100%; display:block; margin:9px 0 0; accent-color:var(--accent) }
select { padding:9px 8px; border-radius:8px; font-size:15px; color:var(--ink); background:var(--wash); border:1px solid var(--border) }
.line,.legend,.legend span,.edge-list button { display:flex; align-items:center; gap:6px }
.line { justify-content:space-between; flex-wrap:wrap; font-size:13px }
.note { padding:14px; background:var(--wash); border-radius:10px; margin:18px 0 }
.note b { color:var(--accent); display:block; margin-bottom:4px }
.net-stats { display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:8px; margin-bottom:22px }
.net-stats div { background:var(--tint); padding:12px; border-radius:10px; font-size:13px }
.net-stats strong { display:block; font-size:clamp(16px,1.32vw,19px); color:var(--accent); margin-top:4px; line-height:1.45; overflow-wrap:anywhere }
.plot,.gantt { padding:14px 16px; border:1px solid var(--border); border-radius:12px; overflow:hidden }
.graph { position:relative; height:185px; margin:15px 3px; border-left:1px solid var(--border); border-bottom:1px solid var(--border);
  background-image:linear-gradient(var(--grid) 1px,transparent 1px),linear-gradient(90deg,var(--grid) 1px,transparent 1px); background-size:12.5% 25% }
.graph svg { width:100%; height:100%; overflow:visible }
.cut,.reference,.dot { position:absolute }
.reference { left:0; right:0; border-top:2px dashed var(--info) }
.cut { top:0; bottom:0; border-left:2px dotted var(--accent) }
.dot { transform:translate(-50%,-50%); width:11px; height:11px; border:2px solid var(--paper); background:var(--accent); border-radius:50% }
.legend { gap:7px 18px; flex-wrap:wrap; margin:14px 0; font-size:13px; justify-content:center; color:var(--accent) }
.legend span::before { content:''; width:9px; height:9px; background:currentColor; border-radius:3px }
.blue { color:var(--info) }
.orange { color:var(--warm) }
.lane,.rank { margin-top:15px }
.track { position:relative; height:23px; border-radius:5px; margin-top:7px; background:var(--wash) }
.track i { position:absolute; height:100%; border-radius:3px; background:var(--accent) }
.lane i { background:color-mix(in srgb,var(--accent) 30%,var(--paper)); border-right:1px solid var(--paper) }
.lane .focus { background:var(--accent) }
.lane:last-child { padding-top:15px; border-top:1px dashed var(--border) }
.lane:last-child i { background:color-mix(in srgb,var(--info) 28%,var(--paper)) }
.lane:last-child .focus,.rank:last-child i { background:var(--info) }
.track .cut { top:-4px; bottom:-4px; border-left:2px dashed var(--warm) }
.ring-view { display:grid; grid-template-columns:1fr 1fr; gap:12px; align-items:center }
.ring { width:100%; max-width:300px; margin:auto }
.ring circle { fill:var(--tint); stroke:var(--accent) }
.ring text { font:600 16px var(--mono); fill:var(--ink) }
.ring .sub { font-size:13px; font-weight:400; fill:var(--muted) }
.ring .other circle { fill:var(--sky); stroke:var(--info) }
.arc { color:var(--muted); stroke-width:2 }
.arc.cross { color:var(--warm) }
.arc.selected { stroke-width:5 }
.edge-list { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:6px }
.edge-list button { border-radius:8px; border:1px solid var(--border); justify-content:center; padding:10px 0 }
.edge-list button:hover,.edge-list button[aria-pressed=true] { background:var(--tint); border-color:var(--accent) }
.edge-list small { margin-left:4px }
.compare { border-radius:9px; border:1px solid var(--border); overflow:hidden }
.compare>* { display:grid; grid-template-columns:0.8fr repeat(3,minmax(0,1fr)); text-align:right; padding:12px; gap:6px; width:100%; align-items:center }
.compare span:first-child { text-align:left }
.compare>div { background:var(--wash); color:var(--ink) }
.compare button { border-top:1px solid var(--border) }
.compare button:hover,.compare button[aria-pressed=true] { background:var(--tint); color:var(--accent); font-weight:600 }
.compare button:focus-visible { outline-offset:-3px }
@media(max-width:930px) {
  .ring-view { grid-template-columns:1fr }
  .ring { max-width:238px }
}
@media(max-width:820px) {
  .network { grid-template-columns:minmax(0,1fr); gap:16px }
}
@media(max-width:560px) {
  .plot,.gantt { padding:12px 10px }
  .net-stats { gap:4px }
  .net-stats div { padding:10px 5px; font-size:12px }
  .net-stats strong { font-size:14px }
  .compare>* { padding:10px 5px; gap:3px; font-size:12px }
  .line { font-size:12px }
  .graph { height:140px }
}
@media(max-width:380px){
  .compare>* { font-size:11px; grid-template-columns:38px 1fr 1fr 1.14fr }
  .net-stats strong { font-size:12px }
}
</style>
