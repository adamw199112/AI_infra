// Each item in this teaching template is exactly one token.
const dialogues = [
  ['开始','用户','问题','助手','甲','乙','结束'],
  ['开始','用户','问题','助手','乙','结束']
]
export function supervision({layout,full,eos,isolate,resetPos}) {
  const packed = layout==='packed'
  const tokens = []
  for(const [d,words] of dialogues.entries()) {
    if(d && layout==='single') break
    for(let p=0;p<(packed?words.length:8);p++){
      const i=tokens.length,word=words[p]??'填充',pad=p>=words.length
      const target=!pad && p>0 && (full || p>=4) && (eos || word!=='结束')
      tokens.push({word,pad,target,d,index:i,pos:packed&&!resetPos?i:p})
    }
  }
  const cells=tokens.map(t=>tokens.map(k=>{
    if(t.pad||k.pad||k.index>t.index)return 0
    if(k.d===t.d)return 1
    return packed&&!isolate?2:0
  }))
  return {tokens,cells,targets:tokens.filter(t=>t.target).length,leaks:cells.flat().filter(v=>v===2).length}
}

export function memoryBudget(rank,layers,length,quantized){
  const count=layers*2*(4096+4096)*rank
  const parts=[7000000000*(quantized?0.5:2),quantized?7000000000/64*2:0,
    count*16,length*32*8*4096*2,quantized?4096**2*2:0]
  return {count,parts,total:parts.reduce((n,b)=>n+b,0)}
}

export function dpo(beta,reverse,cached){
  const margin=((-3+6)-(-4+5))*(reverse?-1:1)
  const online=(12+4+12+6)*(cached?1:2)
  return {margin,online,loss:Math.log1p(Math.exp(-beta*margin))}
}

export function relativeRewards(rewards) {
  const avg=rewards.reduce((a,b)=>a+b,0)/rewards.length
  const sigma=Math.sqrt(rewards.reduce((s,x)=>s+(x-avg)**2,0)/rewards.length)
  return {avg,sigma,advantages:rewards.map(r=>sigma?(r-avg)/sigma:0)}
}

// A worker takes one completion at a time. Ties go to the lowest device ID.
export function generate(groups,size,cards) {
  const loads=Array(cards).fill(0)
  const prompts=groups.map(({seconds,rewards})=>{
    const scores=relativeRewards(rewards.slice(0,size))
    const jobs=seconds.slice(0,size).map((duration,i)=>{
      const start=Math.min(...loads),gpu=loads.indexOf(start)
      loads[gpu]+=duration
      return {start,gpu,duration,end:start+duration,reward:rewards[i]}
    })
    return {...scores,jobs}
  })
  return {prompts,loads,seconds:Math.max(...loads)}
}

export function pipeline(trace,{size,cards,interval,sync,limit}) {
  let sampler=0,trainer=0,version=0,source=0,updates=0
  const rows=[],batches=[]
  for(const [i,groups] of trace.entries()){
    const batch=generate(groups,size,cards)
    batches.push(batch)
    const start=sampler,generated=start+batch.seconds,scored=generated+2
    const train=Math.max(scored,trainer),lag=version-source
    const active=batch.prompts.filter(p=>p.sigma>0).flatMap(p=>p.jobs)
    const uniform=groups.length*size-active.length
    const expired=lag>limit?active.length:0
    const accepted=active.length-expired
    const work=accepted?active.reduce((s,j)=>s+j.duration,0):0
    const end=train+(accepted?2+Math.ceil(work/(8-cards)):0)
    const barrier=(i+1)%interval===0 || i===trace.length-1
    rows.push({batch:i+1,size,cards,interval,sync,limit,source,version,lag,start,generated,
      scored,train,end,sync_end:barrier?end+sync:'',uniform,expired,accepted,work})
    if(accepted){ version++; updates++ }
    if(barrier){
      source=version
      sampler=trainer=end+sync
    }else{
      sampler=scored
      trainer=end
    }
  }
  const total=key=>rows.reduce((n,r)=>n+r[key],0)
  return {rows,batches,updates,finish:trainer,accepted:total('accepted'),uniform:total('uniform'),
    expired:total('expired'),rate:total('accepted')*3600/trainer,gpuMinutes:8*trainer/60}
}

export function traceCsv(rows) {
  const keys=Object.keys(rows[0])
  return [keys.join(','),...rows.map(row=>keys.map(k=>row[k]).join(','))].join('\n')+'\n'
}
