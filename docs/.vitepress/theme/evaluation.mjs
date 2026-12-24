// All datasets here and in evaluation.json are small synthetic examples.
export const scenarios={broken:'缺失与重复',complete:'完整',changed:'Q3 内容变化',invalid:'Q5 无效'}
export const changes={none:'配置不变',model:'模型版本',template:'对话模板',tokenizer:'分词器',decode:'解码配置',backend:'推理后端',score:'评分规则'}
export function manifest(scenario,change) {
  const expected=['Q1','Q2','Q3','Q4','Q5']
  const received=scenario==='broken'?['Q1','Q3','Q4','Q4','Q6']:expected
  const rows=[...new Set([...expected,...received])].map(id=>{
    const count=received.filter(x=>x===id).length
    const status=!expected.includes(id)?'额外':!count?'缺失':count>1?'重复':
      scenario==='changed'&&id==='Q3'?'输入变化':scenario==='invalid'&&id==='Q5'?'输出损坏':'可对齐'
    const action=status==='额外'?'隔离':status!=='可对齐'?'重新生成':
      change==='none'?'复用得分':change==='score'?'重新评分':'重新生成'
    return {id,count,status,action}
  })
  const matched=rows.filter(r=>r.status==='可对齐').length
  const rerun=rows.filter(r=>r.action==='重新生成').map(r=>r.id)
  return {rows,received,matched,rerun,reused:expected.length-rerun.length}
}

export const attempts=[
  {gold:'A',outputs:['A',' a ','{"answer":"A"}','B'],tokens:[1,2,6,1]},
  {gold:'B',outputs:['A','B','{"answer":"B"}',null],tokens:[1,1,6,0]},
  {gold:'C',outputs:['c',' C ','D','{"answer":3}'],tokens:[1,2,1,5]}
]
export const rules={strict:'严格匹配',normal:'规范化',structured:'结构化解析'}
export function parseAnswer(raw,rule) {
  if(raw===null||rule==='strict')return raw
  const trimmed=raw.trim()
  if(rule==='normal')return trimmed.toUpperCase()
  if(/^[a-dA-D]$/.test(trimmed))return trimmed.toUpperCase()
  try {
    const obj=JSON.parse(trimmed)
    if(obj && typeof obj.answer==='string' && Object.keys(obj).length===1 &&
      /^[a-dA-D]$/.test(obj.answer))return obj.answer.toUpperCase()
  } catch { /* Non-JSON prose cannot be scored under this rule. */ }
  return null
}
export function passAtK(n,c,k) {
  if(![n,c,k].every(Number.isInteger)||c<0||c>n||k<1||k>n)throw RangeError('Invalid n, c or k')
  let miss=1
  for(let i=0;i<k;i++)miss*=Math.max(n-c-i,0)/(n-i)
  return 1-miss
}
const sum=values=>values.reduce((x,y)=>x+y,0)
export function sampling(rule,k) {
  const rows=attempts.map(({gold,outputs,tokens})=>{
    const votes={}
    const items=outputs.map((raw,i)=>{
      const answer=parseAnswer(raw,rule)
      if(rule==='structured' && answer)votes[answer]=(votes[answer]??0)+1
      const status=raw===null?'超时':answer===null?'解析失败':answer===gold?'正确':'错误'
      return {raw,answer,status,tokens:tokens[i]}
    })
    const hits=items.filter(v=>v.status==='正确').length
    const top=Object.keys(votes).filter(a=>votes[a]===Math.max(...Object.values(votes)))
    return {gold,items,hits,pass:passAtK(items.length,hits,k),vote:top.length===1?top[0]:'弃权'}
  })
  const statuses=rows.flatMap(r=>r.items.map(item=>item.status))
  const counts=Object.fromEntries(['正确','错误','解析失败','超时'].map(key=>[key,statuses.filter(v=>v===key).length]))
  return {rows,counts,first:rows.filter(r=>r.items[0].status==='正确').length/rows.length,
    score:sum(rows.map(r=>r.pass))/rows.length,expectedTokens:sum(attempts.map(r=>sum(r.tokens)*k/r.tokens.length)),
    prefixTokens:sum(attempts.map(r=>sum(r.tokens.slice(0,k))))}
}

const decisions=['LR','RL','RL','LL','RR','TT','RT','XL']
export const positions={L:'左',R:'右',T:'平',X:'无效'}
export function judging(swapped) {
  const rows=decisions.map(([left,right],i)=>{
    const a=({L:'A',R:'B'})[left]??positions[left]
    const b=({L:'B',R:'A'})[right]??positions[right]
    const kind=[a,b].includes('无效')?'无效':a===b?(a==='平'?'双平':'稳定'):
      [a,b].includes('平')?'胜平变化':'翻转'
    return {id:'Q'+(i+1),a,b,kind,pick:swapped?b:a,raw:swapped?right:left}
  })
  const count=x=>rows.filter(r=>r.pick===x).length
  return {rows,A:count('A'),B:count('B'),ties:count('平'),invalid:count('无效')}
}

// Each draw resamples both answers together. Blocks keep five related items intact.
export function resample(grouped,seed) {
  const n=grouped?20:100
  const deltas=Array.from({length:100},(_,i)=>i>=60&&i<72?1:i>=72&&i<82?-1:0)
  const units=grouped?Array.from({length:n},(_,i)=>sum(deltas.slice(i*5,i*5+5))):deltas
  const draws=[]
  let state=seed
  for(let i=0;i<2000;i++){
    let value=0
    for(let j=0;j<n;j++){
      state=(Math.imul(1664525,state)+1013904223)>>>0
      value+=units[Math.floor(state*n/4294967296)]
    }
    draws.push(value)
  }
  const first=draws[0]
  draws.sort((a,b)=>a-b)
  const bins=Array(41).fill(0) // two percentage points per bin, tails pooled
  for(const v of draws)bins[Math.min(40,Math.max(0,20+Math.floor(v/2)))]++
  return {first,low:draws[49],high:draws[1949],bins}
}

export const groups={faq:'常规问答',key:'关键业务'}
export function wilson(hits,n) {
  const p=hits/n,z=1.96,den=1+z*z/n
  const center=(p+z*z/(2*n))/den
  const half=z*Math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
  return [Math.max(0,center-half)*100,Math.min(1,center+half)*100]
}
export function release(data,{weight,min,drop,latency,cost}) {
  const parts=Object.keys(groups).map(group=>{
    const items=data.filter(r=>r.group===group),n=items.length
    const base=sum(items.map(r=>r.base)),candidate=sum(items.map(r=>r.candidate))
    const regressions=items.filter(r=>r.base>r.candidate).map(r=>r.id)
    return {group,n,weight:group==='key'?weight:100-weight,base,candidate,
      diff:(candidate-base)*100/n,interval:wilson(candidate,n),regressions,items}
  })
  // Use a common integer denominator for all empirical probabilities.
  const denom=parts[0].n*parts[1].n
  const rows=data.map(r=>{
    const p=parts.find(p=>p.group===r.group)
    return {...r,delta:r.candidate-r.base,units:p.weight*(denom/p.n)}
  })
  const weighted=key=>sum(rows.map(r=>r.units*r[key]))
  const base=weighted('base')/denom,candidate=weighted('candidate')/denom
  const totalCost=weighted('milli_yuan'),price=totalCost/(100*denom)
  let cum=0
  const p95=[...rows].sort((a,b)=>a.ms-b.ms).find(r=>(cum+=r.units)>=95*denom).ms
  const verdict=ok=>ok?'通过':'未通过'
  const checks=[
    {id:'overall',name:'加权正确率不下降',status:verdict(weighted('delta')>=0)},
    ...parts.map(p=>({id:p.group,name:groups[p.group],status:p.n<min?'证据不足':
      verdict((p.base-p.candidate)*100<=drop*p.n)})),
    {id:'p95',name:'加权 P95',status:verdict(p95<=latency)},
    {id:'price',name:'每千次费用',status:verdict(totalCost<=cost*100*denom)}
  ]
  const status=checks.some(c=>c.status==='未通过')?'未通过':checks.some(c=>c.status==='证据不足')?'证据不足':'通过'
  return {rows,parts,checks,base,candidate,diff:weighted('delta')/denom,p95,price,status}
}
export function reportCsv(run,options,detail) {
  const fixed=v=>v.toFixed(2)
  const {min,drop,latency,cost}=options
  const lines=detail?
    [['id','group','base','candidate','ms','milli_yuan','delta','traffic_pct'],...run.rows.map(r=>
      [r.id,r.group,r.base,r.candidate,r.ms,r.milli_yuan,r.delta,(r.units/(run.parts[0].n*run.parts[1].n)).toFixed(6)])]:
    [['group','count','traffic_pct','base_pct','candidate_pct','delta_pp','wilson_low','wilson_high','regressions',
      'min_count','max_drop_pp','p95_ms','max_ms','yuan_per_1000','max_yuan','status'],
      ...run.parts.map((p,i)=>[p.group,p.n,p.weight,fixed(100*p.base/p.n),fixed(100*p.candidate/p.n),
        fixed(p.diff),...p.interval.map(fixed),p.regressions.join('|'),min,drop,'','','','',run.checks[i+1].status]),
      ['overall',run.rows.length,100,fixed(run.base),fixed(run.candidate),fixed(run.diff),'','','','','',
        run.p95,latency,fixed(run.price),cost,run.status]]
  return lines.map(row=>row.join(',')).join('\n')+'\n'
}
