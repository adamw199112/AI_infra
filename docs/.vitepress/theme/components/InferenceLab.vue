<script setup>
import { computed, ref } from 'vue'
import { RotateCcw } from '@lucide/vue'
import { sampleWeights, quantize, sampling, target, costs } from '../inference.mjs'

const { id } = defineProps({id:{type:String,required:true}})
const settings = {
  quantization: {
    defaults:[4,8,6],
    goal:'把分组从 8 改成 4。哪四个权重恢复得更准？再改用 8 位，比较紧凑编码需要的字节数。',
    note:'对称量化，恰好落在两个整数中间时取偶数。每组的尺度按 2 字节计费，演示运算保留完整浮点精度。字节数不含对齐与文件头。'
  },
  sampling: {
    defaults:[60,75],
    goal:'把草稿与目标分布设成相同，再把草稿集中到一个词上。每次比较直接接受的比例和最终分布。',
    note:'只计算下一位置的完整概率。绿色是直接接受的概率质量，蓝色是拒绝后补回的部分。数值按显示精度舍入。'
  },
  'draft-cost': {
    defaults:[80,10,5,4],
    goal:'保持每步成本不变，把接受概率从 80% 降到 30%。什么时候直接让目标模型解码更快？',
    note:'假设前面都命中时，下一步命中概率固定。每轮耗时为一次常规解码，加上逐个草稿的生成成本与额外验证成本。忽略尾轮截断、并发与缓存开销。'
  }
}[id]
const inputs = ref([...settings.defaults])
function reset(){ inputs.value = [...settings.defaults] }
const fmt = (x,n=3)=>Number(x.toFixed(n)).toString()
const pct = x=>fmt(100*x,1)+'%'
const weights = computed(()=>[...sampleWeights,inputs.value[2]])
const quant = computed(()=>quantize(weights.value,inputs.value[0],inputs.value[1]))
const prob = computed(()=>sampling(inputs.value[0]/100,inputs.value[1]/100))
const cost = computed(()=>costs(...inputs.value.slice(0,3).map(x=>x/100)))
const chosen = computed(()=>cost.value.results[inputs.value[3]])
const maxSpeed = computed(()=>Math.max(1.2,cost.value.best.speed*1.06))
const words = ['甲','乙','丙']
const stats = computed(()=>{
  if(id==='quantization')return [
    ['均方误差',fmt(quant.value.mse,6)],
    ['最大绝对误差',fmt(Math.max(...quant.value.rows.map(r=>Math.abs(r.error))),4)],
    ['编码与尺度',quant.value.bytes+' B']]
  if(id==='sampling')return [
    ['直接接受',pct(prob.value.accept)],
    ['需要补采',pct(1-prob.value.accept)],
    ['最终概率和',pct(prob.value.total.reduce((a,b)=>a+b,0))]]
  return [['每轮产出',fmt(chosen.value.output,2)+' 枚'],
          ['所选加速比',fmt(chosen.value.speed,2)+'×'],
          ['预测最优',cost.value.best.k?'K = '+cost.value.best.k:'常规解码']]
})
</script>

<template>
  <section class="inference" :class="id" aria-label="推理优化实验">
    <div class="panel">
      <div class="input-head"><h2>实验参数</h2><button class="text-link" @click="reset"><RotateCcw :size="15"/>重置</button></div>
      <template v-if="id==='quantization'">
        <label>权重位宽<select v-model.number="inputs[0]"><option v-for="n in [4,8]" :key="n" :value="n">INT{{n}}</option></select></label>
        <label>每组权重数<select v-model.number="inputs[1]"><option v-for="n in [8,4,2]" :key="n" :value="n">{{n}}</option></select></label>
        <label>第 8 个权重<b>{{inputs[2]}}</b><input type="range" min="0" max="12" step=".25" v-model.number="inputs[2]"></label>
      </template>
      <template v-else-if="id==='sampling'">
        <label>草稿选甲的概率<b>{{inputs[0]}}%</b><input type="range" min="0" max="100" step="5" v-model.number="inputs[0]"></label>
        <label>余量中分给乙的比例<b>{{inputs[1]}}%</b><input type="range" min="0" max="100" step="2.5" v-model.number="inputs[1]"></label>
        <div class="shortcuts">
          <button @click="inputs=[20,62.5]">相同分布</button>
          <button @click="inputs=[100,0]">只选甲</button>
        </div>
      </template>
      <template v-else>
        <label>每步接受概率<b>{{inputs[0]}}%</b><input type="range" min="0" max="100" step="1" v-model.number="inputs[0]"></label>
        <label>每枚草稿成本<b>{{inputs[1]}}%</b><input type="range" min="0" max="100" v-model.number="inputs[1]"></label>
        <label>每枚额外验证成本<b>{{inputs[2]}}%</b><input type="range" min="0" max="100" v-model.number="inputs[2]"></label>
        <p>成本均以目标模型单步耗时为 100%。点击右侧或下方的条形切换草稿长度。</p>
      </template>
      <div class="challenge"><strong>动手试试</strong>{{settings.goal}}</div>
    </div>
    <div class="display">
      <div class="readout" aria-live="polite">
        <div v-for="[name,value] in stats" :key="name">{{name}}<strong>{{value}}</strong></div>
      </div>
      <template v-if="id==='quantization'">
        <h2>逐项比较</h2>
        <p class="key"><i/>原始权重<i class="blue"/>还原权重</p>
        <div class="weight row-head"><span>序号</span><span>权重</span><span>尺度</span><span>整数</span><span>还原</span></div>
        <div v-for="(r,i) in quant.rows" :key="i" class="weight" :class="{divider:i%inputs[1]===0}">
          <span>{{i+1}}</span>
          <div>
            <span>{{fmt(r.x)}}</span>
            <div class="pair"><i v-for="(v,j) in [r.x,r.restored]" :key="j" :class="{blue:j}" :style="{width:pct(Math.abs(v)/Math.max(1.1,inputs[2]))}"/></div>
          </div>
          <span>{{fmt(r.scale,4)}}</span><span>{{r.code}}</span><span>{{fmt(r.restored,4)}}</span>
        </div>
        <p>条长代表绝对值。虚线分隔不同的量化组。</p>
      </template>
      <template v-else-if="id==='sampling'">
        <h2>一次采样的概率去向</h2>
        <p class="key"><i/>直接接受<i class="blue"/>拒绝后补回</p>
        <div v-for="(name,i) in words" :key="name" class="distribution">
          <strong>{{name}} <span>{{pct(prob.total[i])}}</span></strong>
          <div class="bar"><i :style="{width:pct(prob.common[i])}"/><i class="blue" :style="{width:pct(prob.residual[i])}"/></div>
          <p>目标 {{pct(target[i])}} · 草稿 {{pct(prob.q[i])}} · 被提议时接受 {{prob.q[i] ? pct(prob.common[i]/prob.q[i]) : '—'}}</p>
        </div>
        <p class="summary" v-if="prob.accept<1-1e-12">发生拒绝后，按甲、乙、丙的顺序，以 {{prob.conditional.map(pct).join('、')}} 的概率补采。</p>
        <p class="summary" v-else>两个分布相同，直接接受全部提议，无需补采。</p>
      </template>
      <template v-else>
        <h2>预测加速比</h2>
        <p>竖线为常规解码的 1× 基准。超过竖线才有收益。</p>
        <button class="speed" v-for="r in cost.results" :key="r.k" :aria-pressed="inputs[3]===r.k" @click="inputs[3]=r.k">
          <span>{{r.k?'K = '+r.k:'常规'}}</span>
          <span class="bar"><i :style="{width:pct(r.speed/maxSpeed)}"/><em :style="{left:pct(1/maxSpeed)}"/></span>
          <span>{{r.speed.toFixed(2)}}×</span>
        </button>
        <p class="summary">当前每轮耗时相当于 {{fmt(chosen.time)}} 次常规解码。每枚输出耗时约为常规解码的 {{pct(1/chosen.speed)}}。</p>
      </template>
      <p class="note">{{settings.note}}</p>
    </div>
  </section>
</template>

<style scoped>
.inference { display:grid; grid-template-columns:minmax(255px, .9fr) minmax(0,1.85fr); align-items:start; gap:22px; font-size:14px; color:var(--body); font-variant-numeric:tabular-nums }
.panel,.display { padding:clamp(15px,2vw,26px); border:1px solid var(--border); border-radius:16px; min-width:0 }
h2 { color:var(--ink); font-size:19px }
.input-head,.key,.shortcuts { display:flex; gap:8px; align-items:center; flex-wrap:wrap }
.input-head { justify-content:space-between }
label { display:block; margin:21px 0 }
label b,.distribution strong span { float:right; color:var(--accent) }
input,select { display:block; width:100%; margin:10px 0; accent-color:var(--accent); cursor:pointer }
select { border-radius:8px; border:1px solid var(--border); background:var(--wash); padding:9px }
input { margin-inline:0 }
.shortcuts button,.challenge,.summary { background:var(--wash); padding:12px; border-radius:9px }
.shortcuts button { padding:7px 12px; color:var(--accent) }
.shortcuts button:hover { background:var(--tint) }
p,.challenge { font-size:13px; line-height:1.8; margin:10px 0 14px }
.challenge { margin:23px 0 0 }
.challenge strong { color:var(--ink); display:block; margin-bottom:5px }
.readout { display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:8px; margin-bottom:24px; font-size:13px }
.readout div { background:var(--tint); padding:12px 10px; border-radius:9px }
.readout strong { color:var(--accent); font-size:clamp(17px,1.55vw,22px); display:block; overflow-wrap:anywhere; margin-top:6px }
i { height:100%; display:block; background:var(--solid) }
i.blue { background:#628de5 }
.key i { width:10px; height:10px; border-radius:3px }
.key i.blue { margin-left:10px }
.weight { display:grid; grid-template-columns:.45fr 1.7fr 1fr .6fr 1fr; gap:8px; align-items:center; padding:8px 0; text-align:right }
.weight>div,.weight>span:first-child,.weight>span:nth-child(2) { text-align:left }
.weight>div { display:flex; align-items:center; gap:8px }
.weight>div span { width:40px; flex:none }
.pair { display:grid; gap:4px; flex:1 }
.pair i { height:5px; border-radius:2px }
.divider { border-top:1px dashed var(--border) }
.row-head { color:var(--muted); font-size:13px }
.bar { position:relative; display:flex; height:15px; background:var(--wash); border-radius:4px; overflow:hidden }
.distribution .bar { margin:9px 0 5px; height:22px }
.distribution { border-top:1px solid var(--border); padding-top:14px }
.speed { display:grid; grid-template-columns:48px minmax(0,1fr) 54px; align-items:center; text-align:left; padding:8px; width:100%; border-radius:8px }
.speed span:last-child { text-align:right }
.speed[aria-pressed=true],.speed:hover { background:var(--tint); color:var(--accent) }
.speed[aria-pressed=false] i { background:#83baa9 }
.speed em { position:absolute; width:2px; height:100%; background:var(--ink) }
.note { border-top:1px solid var(--border); padding-top:12px; margin-bottom:0; color:var(--muted) }
@media(max-width:890px) {
  .inference { grid-template-columns:1fr; gap:14px }
  .panel { display:grid; grid-template-columns:1fr 1fr; gap:12px }
  .input-head,.challenge,.panel>p { grid-column:1/-1 }
  label,.challenge { margin:0 }
}
@media(max-width:560px){
  .panel { grid-template-columns:1fr }
  label { margin:0 }
  .readout { gap:4px; font-size:12px }
  .readout div { padding:9px 5px }
  .readout strong { font-size:clamp(13px,3.32vw,17px) }
  .weight { gap:3px; font-size:12px; grid-template-columns:30px 1.5fr 1fr .6fr 1fr }
  .weight>div { gap:3px }
  .weight>div span { width:32px }
  .pair { min-width:12px }
}
</style>
