<script setup>
import { ref, computed, onBeforeUnmount, watch } from 'vue'
import { Play, Pause, ChevronLeft, ChevronRight, RotateCcw } from '@lucide/vue'
import { simulations } from '../simulations.mjs'
const props = defineProps({id:{type:String,required:true}})
const model = simulations[props.id]
const defaults = () => model.fields.map(f=>f.options[0])
const params = ref(defaults())
const step = ref(0)
const frames = computed(()=>model.run(...params.value))
const last = computed(()=>frames.value.length-1)
const now = computed(()=>frames.value[step.value])
const playing = ref(false)
let timer
function pause(){
  clearInterval(timer)
  playing.value=false
}
function seek(i){
  pause()
  step.value=Math.min(last.value,Math.max(0,i))
}
function play(){
  if(playing.value) return pause()
  if(step.value===last.value) step.value=0
  playing.value=true
  timer=setInterval(()=>{
    if(step.value<last.value) step.value++
    if(step.value===last.value) pause()
  },1350)
}
function reset(){params.value=defaults(); seek(0)}
watch(params,()=>seek(0),{deep:true,flush:'sync'})
onBeforeUnmount(pause)
function point(i,n,r=78){
  const angle=i*2*Math.PI/n-Math.PI/2
  return {x:120+r*Math.cos(angle),y:110+r*Math.sin(angle)}
}
</script>
<template>
  <section class="walk" :class="id" aria-label="逐步模拟">
    <div class="controls">
      <label v-for="(f,i) in model.fields" :key="f.name">{{f.name}}
        <select v-model="params[i]">
          <option v-for="v in f.options" :key="v" :value="v">{{v}}</option>
        </select>
      </label>
      <button @click="reset" class="text-link"><RotateCcw :size="15"/>重置</button>
    </div>
    <div class="transport">
      <button @click="play" class="btn primary"><component :is="playing?Pause:Play" :size="16"/>{{playing?'暂停':step===last?'重播':'播放'}}</button>
      <button @click="seek(step-1)" :disabled="step===0" aria-label="上一步"><ChevronLeft/></button>
      <input type="range" aria-label="模拟步骤" min="0" :max="last" :value="step" @input="seek(+$event.target.value)">
      <button @click="seek(step+1)" :disabled="step===last" aria-label="下一步"><ChevronRight/></button>
      <span>{{step+1}} / {{last+1}}</span>
    </div>
    <div class="scene">
      <div class="status" aria-live="polite">
        <h2>{{now.title}}</h2><p>{{now.note}}</p>
      </div>
      <div class="stats">
        <div v-for="[name,value] in now.stats" :key="name">{{name}}<strong>{{value}}</strong></div>
      </div>
      <div class="diagram-area">
        <svg v-if="id==='ring'" viewBox="0 0 240 220" role="img" aria-label="按顺时针方向传递分片">
          <defs><marker id="direction" markerWidth="6" markerHeight="6" refX="5" refY="3" orient="auto"><path d="M0 0L6 3L0 6Z" fill="var(--accent)"/></marker></defs>
          <g v-for="(_,i) in now.grids" :key="i">
            <path :d="`M${point(i+.05*params[0],params[0]).x} ${point(i+.05*params[0],params[0]).y} A78 78 0 0 1 ${point(i+1-.05*params[0],params[0]).x} ${point(i+1-.05*params[0],params[0]).y}`" marker-end="url(#direction)" fill="none" stroke="var(--accent)" stroke-width="2"/>
            <circle :cx="point(i,params[0]).x" :cy="point(i,params[0]).y" r="19" fill="var(--solid)"/>
            <text v-bind="point(i,params[0])" fill="white">R{{i}}</text>
            <text v-if="now.send.length" v-bind="point(i+.5,params[0],98)" fill="var(--accent)">C{{now.send[i]}}</text>
          </g>
        </svg>
        <div class="panels">
          <div v-for="(g,j) in now.grids" :key="j">
            <h3>{{g.title}}</h3>
            <div class="cells" :style="{'--cols':g.cols}">
              <span v-for="(v,i) in g.cells" :key="i" :class="{hot:v.active}" :title="v.tip">{{v.value}}</span>
            </div>
          </div>
        </div>
      </div>
    </div>
    <div class="goal"><b>动手试试</b>{{model.goal}}</div>
  </section>
</template>
<style scoped>
.walk { border:1px solid var(--border); border-radius:18px; overflow:hidden; font-size:14px; --pad:clamp(14px,3vw,30px) }
.controls,.controls label,.transport,.stats,.diagram-area { display:flex; align-items:center; gap:16px }
.controls,.transport,.goal { background:var(--wash); padding:18px var(--pad); flex-wrap:wrap }
.controls label { gap:10px; flex-wrap:wrap }
.controls button { margin-left:auto }
select { border:1px solid var(--border); border-radius:7px; background:var(--paper); padding:6px 11px }
.transport { padding-top:0; flex-wrap:nowrap; font-variant-numeric:tabular-nums }
.transport .btn { padding:0 14px; height:37px; font-size:14px }
.transport button:disabled { opacity:.35; cursor:default }
.transport input { flex:1; min-width:20px; width:100%; accent-color:var(--accent); cursor:pointer }
.scene { padding:var(--pad) }
.status h2 { font-size:21px; overflow-wrap:anywhere }
.status p,.goal { color:var(--body); line-height:1.8 }
.status p { margin:9px 0 20px; min-height:3.6em }
.stats { align-items:stretch; gap:10px; margin-bottom:22px }
.stats>div { background:var(--tint); border-radius:10px; flex:1; padding:12px 15px; font-size:13px; color:var(--body) }
.stats strong { display:block; font-size:clamp(16px,2vw,24px); color:var(--accent); font-variant-numeric:tabular-nums }
.panels { display:grid; flex:1; min-width:0; gap:16px }
.cells { display:grid; grid-template-columns:repeat(var(--cols), minmax(0,1fr)); gap:5px }
.cells span { display:grid; place-items:center; text-align:center; min-height:36px; font:500 14px/1.55 var(--mono); background:var(--wash); border:1px solid var(--border); border-radius:6px; transition:background-color .28s,color .28s }
.cells .hot { background:var(--solid); border-color:var(--solid); color:white; font-weight:700 }
.panels h3 { margin-bottom:8px; color:var(--body); font-size:14px; font-weight:600 }
.tiles .panels { grid-template-columns:repeat(3,minmax(0,1fr)) }
.tiles .cells span { aspect-ratio:1 }
.warps .panels { grid-template-columns:repeat(2,minmax(0,1fr)) }
.diagram-area svg { width:38%; max-width:330px; font-size:13px; text-anchor:middle; dominant-baseline:central; font-weight:600 }
.goal b { color:var(--accent); margin-right:10px }
@media(max-width:750px){
  .transport { gap:6px; font-size:12px }
  .transport .btn { padding:0 9px; gap:5px }
  .stats { gap:5px }
  .stats>div { padding:9px 6px; font-size:12px; text-align:center }
  .controls { gap:9px; align-items:start }
  .controls label { flex-direction:column; gap:5px; align-items:start; font-size:12px }
  .controls button { font-size:12px; align-self:end; height:34px }
  .cells { gap:3px }
  .diagram-area { flex-direction:column }
  .diagram-area svg { width:60%; max-width:205px }
  .panels { width:100% }
  .tiles .panels,.warps .panels { grid-template-columns:repeat(2,minmax(0,1fr)) }
  .tiles .cells span { min-height:24px }
  .tiles .panels>div:last-child { grid-column:1/-1; width:50%; justify-self:center }
  .flash .cells { grid-template-columns:repeat(4,minmax(0,1fr)) }
  .cells span { font-size:12px }
}
@media(max-width:525px){
  .warps .panels { grid-template-columns:1fr }
  .pages .cells span { font-size:clamp(10px,2.75vw,13px) }
}
@media(prefers-reduced-motion:reduce){.cells span { transition:none }}
</style>
