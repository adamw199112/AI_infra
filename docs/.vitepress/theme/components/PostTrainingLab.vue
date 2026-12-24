<script setup>
import { computed,ref,watch } from 'vue'
import { RotateCcw,Download } from '@lucide/vue'
import { supervision,memoryBudget,dpo,relativeRewards,pipeline,traceCsv } from '../post-training.mjs'
import trace from '../rollouts.json'

const {id}=defineProps({id:{type:String,required:true}})
const defaults={
  labels:{layout:'single',full:false,eos:true,isolate:true,resetPos:true,index:4},
  adapters:{rank:16,layers:32,length:2048,bits:4},
  preference:{mode:'dpo',reverse:false,cached:false,beta:0.1,lag:0},
  rollout:{size:4,cards:4,interval:2,sync:4,limit:1,batch:1}
}
const hints={
  labels:'把两条对话打包，关闭注意力隔离。标签数变了吗？观察左下角多出的色块，再试着只重置位置编号。',
  adapters:'先把秩翻倍，再把长度翻倍。两次增加了多少 GiB？比较两种基座，看看哪些开销始终相同。',
  preference:'交换偏好顺序，再打开参考缓存。哪一步改变了损失？切到 GRPO，把策略版本差从 1 调到 2。',
  rollout:'把同步间隔从 2 批改成 3 批，点第 3 批。总耗时缩短了，为什么每小时接收的回答反而更少？'
}
const s=ref({...defaults[id]})
const reset=()=>{s.value={...defaults[id]}}
const labels=computed(()=>supervision(s.value))
const token=computed(()=>labels.value.tokens[s.value.index])
if(id==='labels') watch(()=>s.value.layout,layout=>{
  s.value.index=4
  if(layout!=='packed')s.value.isolate=s.value.resetPos=true
},{flush:'sync'})
const gb=bytes=>(bytes/2**30).toFixed(3)
const budgets=computed(()=>[16,4].map(bits=>{
  const {rank,layers,length}=s.value
  return {bits,...memoryBudget(rank,layers,length,bits===4)}
}))
const chosen=computed(()=>budgets.value.find(b=>b.bits===s.value.bits))
const parts=['基座权重','分组尺度','适配器及训练状态','保留的激活','反量化临时区']
const formats={4:'四位基座',16:'BF16 基座'}
const pair=computed(()=>dpo(s.value.beta,s.value.reverse,s.value.cached))
const answers=[{name:'甲',n:4,logp:-3,ref:-4},{name:'乙',n:6,logp:-6,ref:-5}]
const rewards=[1,0,1,0]
const normalized=relativeRewards(rewards)
const splits=[2,4,6]
const runs=computed(()=>Object.fromEntries(splits.map(cards=>[cards,pipeline(trace,{...s.value,cards})])))
const run=computed(()=>runs.value[s.value.cards])
const row=computed(()=>run.value.rows[s.value.batch-1])
const batch=computed(()=>run.value.batches[s.value.batch-1])
const legend=['生成','打分','训练','同步']
const blocks=r=>[[r.start,r.generated],[r.generated,r.scored],[r.train,r.end],[r.end,r.sync_end||r.end]]
const pct=(x,max)=>100*x/max+'%'
const stats=computed(()=>{
  if(id==='labels')return [['输入槽位',labels.value.tokens.length],['有效标签',labels.value.targets],['跨段可见对',labels.value.leaks]]
  if(id==='adapters')return [['可训练参数',(chosen.value.count/1e6).toFixed(2)+' M'],['激活 GiB',gb(chosen.value.parts[3])],['合计 GiB',gb(chosen.value.total)]]
  if(id==='preference'){
    if(s.value.mode==='dpo')return [['偏好差值',pair.value.margin],['DPO 损失',pair.value.loss.toFixed(4)],['前向 token',pair.value.online]]
    return [['采样回答',4],['版本差',s.value.lag],['接收回答',s.value.lag<=1?4:0]]
  }
  return [['总耗时',run.value.finish+' 秒'],['接收回答',run.value.accepted+' 条'],['每小时接收',run.value.rate.toFixed(1)]]
})
function download() {
  const {cards,size,interval,sync,limit}=s.value
  const a=document.createElement('a')
  a.href=URL.createObjectURL(new Blob([traceCsv(run.value.rows)],{type:'text/csv;charset=utf-8'}))
  a.download=`rollout-g${cards}-n${size}-k${interval}-s${sync}-v${limit}.csv`
  a.click()
  setTimeout(()=>URL.revokeObjectURL(a.href),1000)
}
</script>

<template>
  <section class="post">
    <div class="panel">
      <div class="between"><h2>实验参数</h2><button class="text-link" @click="reset"><RotateCcw :size="15"/>重置</button></div>
      <template v-if="id==='labels'">
        <label>样本布局<select v-model="s.layout"><option value="single">单条 A</option><option value="padded">两条补齐</option><option value="packed">两条打包</option></select></label>
        <label>监督范围<select v-model="s.full"><option :value="false">助手回答</option><option :value="true">全文</option></select></label>
        <label><input type="checkbox" v-model="s.eos">监督结束符</label>
        <label><input type="checkbox" v-model="s.isolate" :disabled="s.layout!=='packed'">隔离两段注意力</label>
        <label><input type="checkbox" v-model="s.resetPos" :disabled="s.layout!=='packed'">按段重置位置编号</label>
        <p>每个词块代表一个 token。补齐时每行 8 个位置，打包时移除填充，两项边界设置随之解锁。</p>
      </template>
      <template v-else-if="id==='adapters'">
        <label>冻结基座<select v-model.number="s.bits"><option :value="16">BF16 基座</option><option :value="4">四位基座</option></select></label>
        <label>LoRA 秩<select v-model.number="s.rank"><option v-for="n in [4,8,16,32,64]" :key="n" :value="n">{{n}}</option></select></label>
        <label>加适配器的层数<select v-model.number="s.layers"><option v-for="n in [16,24,32]" :key="n" :value="n">{{n}} 层</option></select></label>
        <label>序列长度<select v-model.number="s.length"><option v-for="n in [512,1024,2048,4096,8192]" :key="n" :value="n">{{n}} token</option></select></label>
        <p>70 亿个冻结参数，32 层，微批大小为 1。每个选中层的 Q、V 都是 4096 × 4096 的方阵。</p>
      </template>
      <template v-else-if="id==='preference'">
        <label>训练方式<select v-model="s.mode"><option value="dpo">DPO · 离线偏好对</option><option value="ppo">PPO · 在线采样</option><option value="grpo">GRPO · 成组采样</option></select></label>
        <template v-if="s.mode==='dpo'">
          <label>损失系数 β<select v-model.number="s.beta"><option v-for="n in [0.1,0.2,0.5,1]" :key="n" :value="n">{{n}}</option></select></label>
          <label><input type="checkbox" v-model="s.reverse">交换偏好顺序</label>
          <label><input type="checkbox" v-model="s.cached">使用参考分数缓存</label>
          <p>同一个 12 token 的提示词，配两条候选回答。只对回答的条件对数概率求和。</p>
        </template>
        <template v-else>
          <label>策略版本差 <b>{{s.lag}}</b><input type="range" min="0" max="2" v-model.number="s.lag"></label>
          <p>教学队列只接收落后不超过一版的回答。这条规则用于演示，不保证训练稳定。</p>
        </template>
      </template>
      <template v-else>
        <label>生成与训练分卡<select v-model.number="s.cards"><option v-for="n in splits" :key="n" :value="n">生成 {{n}} 张 · 训练 {{8-n}} 张</option></select></label>
        <label>每组回答数<select v-model.number="s.size"><option v-for="n in [2,4,8]" :key="n" :value="n">{{n}} 条</option></select></label>
        <label>同步间隔<select v-model.number="s.interval"><option v-for="n in 3" :key="n" :value="n">每 {{n}} 批</option></select></label>
        <label>单次同步 <b>{{s.sync}} 秒</b><input type="range" min="0" max="24" v-model.number="s.sync"></label>
        <label>允许的版本差 <b>{{s.limit}}</b><input type="range" min="0" max="2" v-model.number="s.limit"></label>
        <button class="text-link" @click="download"><Download :size="15"/>导出逐批 CSV</button>
      </template>
      <div class="note"><b>动手试试</b>{{hints[id]}}</div>
    </div>
    <div class="panel report">
      <div class="post-stats" aria-live="polite"><div v-for="[label,value] in stats" :key="label">{{label}}<strong>{{value}}</strong></div></div>
      <template v-if="id==='labels'">
        <h2>哪个位置负责预测这个词？</h2>
        <p>选择词块查看一条预测。绿色表示参与损失，灰色表示忽略。下方数字是模型的位置编号。</p>
        <div class="tokens" v-for="(name,d) in (s.layout==='single'?['A']:['A','B'])" :key="d">
          <b>{{name}}</b>
          <template v-for="t in labels.tokens" :key="t.index">
            <button v-if="t.d===d" :class="{active:t.target,pad:t.pad}" :aria-pressed="t.index===s.index" :aria-label="name+' 段第 '+t.pos+' 位 '+t.word" @click="s.index=t.index">{{t.word}}<small>{{t.pos}}</small></button>
          </template>
        </div>
        <div class="note">
          <b>{{token.d?'B':'A'}} 段 · {{token.word}} · 位置 {{token.pos}}</b>
          <template v-if="token.target">用位置 {{token.pos-1}}「{{labels.tokens[token.index-1].word}}」的输出预测「{{token.word}}」。这项损失计入平均值。</template>
          <template v-else>{{token.pad?'填充只用于对齐。':token.word==='开始'?'段首没有同段的前一个位置。':token.word==='结束'?'当前设置忽略结束符。':'这部分提供上下文，不承担预测目标。'}}该标签记为 −100。</template>
        </div>
        <h3>注意力范围 · 查询位置 × 可见位置</h3>
        <div class="attention">
          <div class="matrix" role="img" :aria-label="'有 '+labels.leaks+' 对跨段注意力'">
            <div v-for="(line,i) in labels.cells" :key="i" :class="{focused:i===s.index}">
              <i v-for="(v,j) in line" :key="j" :class="{visible:v===1,leak:v===2}"/>
            </div>
          </div>
          <div class="legend">
            <span><i class="visible"/>同段可见</span><span><i class="leak"/>跨段可见</span><span><i/>不可见或填充</span>
            <p>从上到下看每个查询能读取哪些列。框线标出所选词的查询行。{{s.layout==='padded'?'将两个独立样本并排画在同一张图里。':''}}</p>
          </div>
        </div>
        <p class="note">{{labels.leaks?'B 的 6 个词都能看到 A 的 7 个词。修改标签和位置编号都不能阻止这 42 对跨段访问。':s.layout==='packed'&&!s.resetPos?'两个样本的注意力已隔离。B 的位置仍从 7 开始，需核对模型如何使用位置。':'没有跨样本的注意力。每段首词和填充均已排除在损失之外。'}}</p>
      </template>
      <template v-else-if="id==='adapters'">
        <h2>基座缩小后，哪些部分还在？</h2>
        <p>两根条形图使用同一刻度。点选一行查看明细，所有容量都按 GiB 计算。</p>
        <button class="budget" v-for="b in budgets" :key="b.bits" :aria-pressed="s.bits===b.bits" @click="s.bits=b.bits">
          <span class="between"><b>{{formats[b.bits]}}</b>{{gb(b.total)}} GiB</span>
          <span class="budget-bar"><i v-for="(v,i) in b.parts" :key="i" :class="'c'+i" :style="{width:pct(v,budgets[0].total)}"/></span>
        </button>
        <div class="ledger">
          <div v-for="(n,i) in parts" :key="n" class="between"><span><i :class="'c'+i"/>{{n}}</span><b>{{gb(chosen.parts[i])}} GiB</b></div>
        </div>
        <div class="note"><b>{{chosen.count.toLocaleString('en-US')}} 个可训练参数</b>{{s.layers}} 层 × 2 个投影 × (4096 + 4096) × 秩 {{s.rank}}。每个参数按 16 字节计入权重、梯度、主副本和优化器状态。</div>
        <p>激活假设每个 token 每层保留 8 个宽度为 4096 的 BF16 向量。四位基座每 64 个权重另存一个两字节尺度，并临时还原一个 BF16 方阵。</p>
        <p>教学预算假定以上各项同时驻留，不含框架、通信和分配器开销。实际峰值需要在训练中测量。</p>
      </template>
      <template v-else-if="id==='preference'">
        <template v-if="s.mode==='dpo'">
          <h2>偏好顺序怎样改变损失？</h2>
          <p>点击回答，把它设为更偏好的一条。比较策略模型和固定参考模型对两条回答的打分。</p>
          <div class="pairs">
            <button v-for="(a,i) in answers" :key="a.name" :aria-pressed="s.reverse===Boolean(i)" @click="s.reverse=Boolean(i)">
              <span class="between"><b>回答{{a.name}}</b>{{s.reverse===Boolean(i)?'更偏好':'未选中'}}</span>
              <span class="budget-bar"><i class="c0" style="width:66.6667%"/><i class="c3" :style="{width:pct(a.n,18)}"/></span>
              <span>提示 12 ＋ 回答 {{a.n}}</span>
              <span class="between">策略分数<b>{{a.logp}}</b></span>
              <span class="between">参考分数<b>{{a.ref}}</b></span>
              <span class="between">两者之差<b>{{a.logp-a.ref}}</b></span>
            </button>
          </div>
          <div class="note"><b>偏好差值为 {{s.reverse?'−1 − 1':'1 − (−1)'}} = {{pair.margin}}</b>损失为 ln(1 + exp(−β × 偏好差值))，当前系数为 {{s.beta}}，结果为 {{pair.loss.toFixed(6)}}。</div>
          <h3>这一对回答要做多少前向计算？</h3>
          <div class="ledger">
            <div class="between">策略模型<b>16 + 18 = 34 token</b></div>
            <div class="between">参考模型<b>{{s.cached?'查缓存 · 0 token':'16 + 18 = 34 token'}}</b></div>
          </div>
          <p>按逻辑输入长度计数，未共享提示词前缀，也未计反向传播。{{s.cached?'缓存省去本次参考前向，但首次建缓存仍需计算。参考权重、模板或截断方式变化后需要重算。':'把相同的参考分数预先存下，可以在后续使用同一对回答时省掉参考前向。'}}</p>
        </template>
        <template v-else>
          <h2>这批回答可以进入训练吗？</h2>
          <div class="flow">
            <div><b>01　用策略 v10 生成</b>对同一个提示词采样四次，保留回答、旧策略的逐词对数概率和版本号。</div>
            <div><b>02　奖励打分</b>
              <div class="scores"><span v-for="(r,i) in rewards" :key="i">回答 {{i+1}}<strong>{{r}} 分</strong><small v-if="s.mode==='grpo'">优势 {{normalized.advantages[i]}}</small></span></div>
            </div>
            <div><b>03　{{s.mode==='ppo'?'加入价值估计':'在同组内比较'}}</b>{{s.mode==='ppo'?'典型 PPO 还需要逐步价值估计和回报，单凭四个最终奖励无法还原每一步的优势。':'本例用总体标准差归一化。均值与标准差都是 0.5，奖励 1 和 0 得到的相对优势分别为 1 和 −1。'}}</div>
            <div><b>04　交给训练策略 v{{10+s.lag}}</b>与采样策略相差 {{s.lag}} 版。{{s.lag<=1?'四条都通过版本检查，进入更新队列。':'四条都超过版本差上限，丢弃并请求重新采样。'}}</div>
          </div>
          <p>开启 KL 约束时还要用参考模型打分。它给出偏离程度的基准，采样时的旧策略分数则用于计算概率比。</p>
        </template>
      </template>
      <template v-else>
        <h2>六批回答，哪些真正用于更新？</h2>
        <p>每批包含三个提示词。所有卡从第 0 秒保留至最后一次同步完成。下图每行一批，点击查看明细。</p>
        <div class="legend times"><span v-for="(name,i) in legend" :key="name"><i :class="'c'+i"/>{{name}}</span></div>
        <div class="timeline">
          <button v-for="r in run.rows" :key="r.batch" :aria-label="'查看第 '+r.batch+' 批'" :aria-pressed="s.batch===r.batch" @click="s.batch=r.batch">
            <span>{{r.batch}}</span><span class="track">
              <i v-for="([start,end],i) in blocks(r)" :key="i" :class="'c'+i" :style="{left:pct(start,run.finish),width:pct(end-start,run.finish)}"/>
            </span><span>{{r.accepted}} 条</span>
          </button>
          <div class="between"><span>0 秒</span><span>{{run.finish}} 秒</span></div>
        </div>
        <div class="note">
          <b>第 {{s.batch}} 批 · 采样 v{{row.source}} → 训练前 v{{row.version}}</b>
          {{row.start}}–{{row.generated}} 秒生成，{{row.scored}} 秒打完分。{{row.accepted?'第 '+row.train+' 秒开始训练，第 '+row.end+' 秒更新完成。':'本批跳过更新。'}}{{row.sync_end!==''?'第 '+row.sync_end+' 秒同步完成。':''}}
          <br>同分排除 {{row.uniform}} 条，版本过期 {{row.expired}} 条，接收 {{row.accepted}} 条。
        </div>
        <h3>组内奖励与生成耗时</h3>
        <div class="groups">
          <div v-for="(g,i) in batch.prompts" :key="i">
            <div class="between"><b>提示 {{'ABC'[i]}}</b><span>{{!g.sigma?'同分排除':row.expired?'版本过期':'进入更新'}}</span></div>
            <div class="samples">
              <span v-for="(j,k) in g.jobs" :key="k" :class="{win:j.reward}">{{j.reward}} 分<small>{{j.duration}}s</small></span>
            </div>
          </div>
        </div>
        <p>生成卡各自的忙碌秒数为 {{batch.loads.join('、')}}。最晚的卡在本批开始 {{batch.seconds}} 秒后空闲。{{row.accepted?'本批训练用时为 2 秒加上 '+row.work+' 除以 '+(8-s.cards)+' 后向上取整的秒数。':'本批没有回答用于训练，策略版本保持不变。'}}</p>
        <h3>同一策略下的三种分卡方案</h3>
        <div class="splits">
          <div><span>生成＋训练</span><span>秒</span><span>每小时接收</span><span>卡·分钟</span></div>
          <button v-for="n in splits" :key="n" @click="s.cards=n" :aria-pressed="s.cards===n"><span>{{n}} ＋ {{8-n}}</span><span>{{runs[n].finish}}</span><span>{{runs[n].rate.toFixed(1)}}</span><span>{{runs[n].gpuMinutes.toFixed(2)}}</span></button>
        </div>
        <div class="note"><b>共 {{run.updates}} 次更新 · {{run.gpuMinutes.toFixed(2)}} GPU·分钟</b>共生成 {{18*s.size}} 条，先排除 {{run.uniform}} 条同分回答，再剔除 {{run.expired}} 条过期回答。每小时接收量按整个窗口折算。模拟数据用于比较资源开销，模型质量需另行评估。</div>
      </template>
    </div>
  </section>
</template>
<style scoped>
.post {
  display:grid; grid-template-columns:minmax(264px,1fr) minmax(0,2.12fr); gap:22px; align-items:start;
  color:var(--body); font-size:14px; font-variant-numeric:tabular-nums;
  --green:#087e61; --blue:#4665b6; --purple:#9062ce; --gold:#d7842e; --slate:#77868e;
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
.note,.flow>div { padding:14px; background:var(--wash); border-radius:10px; margin:16px 0; line-height:1.8 }
.note b,.flow b { display:block; color:var(--accent); margin-bottom:4px }
.post-stats { display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:8px; margin-bottom:22px }
.post-stats div { background:var(--tint); padding:12px; border-radius:10px; font-size:13px }
.post-stats strong { display:block; font-size:clamp(16px,1.32vw,19px); color:var(--accent); margin-top:4px; line-height:1.45; overflow-wrap:anywhere }
.tokens,.samples,.scores { display:flex; align-items:center; gap:5px; margin:10px 0 }
.tokens b { width:15px; flex-shrink:0 }
.tokens button,.samples>span,.scores span { flex:1; min-width:0; background:var(--wash); text-align:center; font-size:13px; padding:10px 0; border-radius:7px }
.tokens button { max-width:calc((100% - 55px)/8) }
.tokens .active { background:var(--green); color:white }
.tokens .pad { color:var(--muted); outline:1px dashed var(--border) }
.tokens [aria-pressed=true],.tokens button:hover { outline:2px solid var(--ink); outline-offset:1px }
small,.scores strong { display:block; margin-top:4px; font-size:12px }
.attention { display:grid; grid-template-columns:1.05fr 1fr; gap:20px; align-items:center }
.matrix { display:flex; flex-direction:column; gap:2px; aspect-ratio:1; width:100%; max-width:320px }
.matrix div { display:flex; flex:1; gap:2px }
.matrix i { flex:1; border-radius:2px; background:var(--wash) }
.matrix .focused { outline:1px solid var(--ink); outline-offset:1px }
.legend { display:flex; flex-direction:column; gap:10px; font-size:13px }
.legend i,.ledger i { display:inline-block; width:12px; height:12px; margin-right:6px; border-radius:3px; background:var(--wash); vertical-align:-1px }
.legend p { margin:0 }
.post .visible,.post .c0 { background:var(--green) }
.post .leak,.post .c1 { background:var(--gold) }
.post .c2 { background:var(--blue) }
.post .c3 { background:var(--purple) }
.post .c4 { background:var(--slate) }
.budget,.pairs button { display:block; width:100%; text-align:left; padding:14px; border:1px solid var(--border); border-radius:10px; margin:10px 0 }
.budget-bar { display:flex; height:17px; border-radius:4px; background:var(--border); margin-top:9px; overflow:hidden }
.ledger>div { padding:11px 0; border-bottom:1px solid var(--border) }
.pairs { display:grid; grid-template-columns:1fr 1fr; gap:10px }
.pairs button { margin:0; font-size:13px }
.pairs button>span+span { margin-top:10px }
.flow>div { position:relative; border-left:3px solid var(--accent) }
.scores span { background:var(--paper) }
.scores strong { color:var(--accent); font-size:16px }
.times { flex-direction:row; flex-wrap:wrap; gap:14px; margin:12px 0 }
.timeline button { display:grid; width:100%; grid-template-columns:18px 1fr 38px; gap:6px; align-items:center; padding:7px; font-size:13px; border:1px solid transparent; border-radius:7px; margin:3px 0 }
.track { height:17px; position:relative; border-radius:4px; background:var(--border); overflow:hidden }
.track i { position:absolute; top:0; height:100% }
.timeline .between { margin:5px 52px 0 32px; color:var(--muted); font-size:12px }
.groups>div { margin:12px 0 15px }
.samples .win { color:var(--accent); background:var(--tint) }
.splits>* { display:grid; grid-template-columns:1.1fr .65fr 1.2fr 1fr; gap:4px; text-align:right; padding:10px; border:1px solid transparent; border-radius:8px; width:100%; font-size:13px; margin:4px 0 }
.splits button { background:var(--wash) }
.splits span:first-child { text-align:left }
.report button:not(.tokens button)[aria-pressed=true] { border-color:var(--accent); color:var(--accent); background:var(--tint) }
.report button:hover { border-color:var(--accent) }
@media(max-width:810px){ .post { grid-template-columns:minmax(0,1fr); gap:16px } }
@media(max-width:560px){
  .post-stats { gap:5px }
  .post-stats div { padding:10px 5px; font-size:12px }
  .post-stats strong { font-size:14px }
  .between,.legend,.samples>span,.scores span,.pairs button { font-size:12px }
  .tokens { gap:4px }
  .tokens b { width:10px }
  .tokens button { font-size:12px; max-width:calc((100% - 42px)/8); padding:7px 0 }
  .tokens small,.samples small { font-size:11px }
  .attention { grid-template-columns:1fr; gap:16px }
  .legend { flex-direction:row; flex-wrap:wrap; gap:10px }
  .pairs { gap:6px }
  .pairs button { padding:10px 7px }
  .samples { gap:3px }
  .splits>* { font-size:12px; padding:9px 4px }
}
@media(max-width:380px){
  .tokens button,.samples>span,.splits>* { font-size:11px }
  .scores { gap:3px }
  .scores small { font-size:11px }
}
</style>
