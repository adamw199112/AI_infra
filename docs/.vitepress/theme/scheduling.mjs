// Models are intentionally smaller than any production scheduler.
export function backfill(cards,limit) {
  const fits=cards<=2, inTime=limit<=10
  const early=fits && inTime
  const start=early?0:22
  return {fits,inTime,early,start,end:start+limit,finish:Math.max(22,start+limit),
    reserved:10,idle:20-(early?cards*limit:0)}
}

function score(ids,nic) {
  const a=ids.filter(i=>i<4).length, b=ids.length-a
  return {ids,remote:nic==='A'?b:a,pairs:a*b}
}

export function locality(mask,count,nic) {
  const choices=[]
  function choose(first,ids) {
    if(ids.length===count){
      choices.push(score(ids,nic))
      return
    }
    for(let i=first;i<8;i++) if(mask&(1<<i)) choose(i+1,[...ids,i])
  }
  choose(0,[])
  // A stable sort keeps the lexicographic enumeration order on ties.
  const first=choices[0]
  choices.sort((a,b)=>a.remote-b.remote || a.pairs-b.pairs)
  return {first,best:choices[0],choices}
}

export function groupPlacement(capacity,a,b,atomic) {
  const slots=[]
  const wants={A:a,B:b}
  if(atomic) {
    for(const team of ['A','B']){
      if(capacity-slots.length>=wants[team])
        for(let i=1;i<=wants[team];i++) slots.push(team+i)
    }
  } else {
    for(let i=1;i<=Math.max(a,b);i++){
      for(const team of ['A','B']) if(i<=wants[team] && slots.length<capacity) slots.push(team+i)
    }
  }
  const have={A:slots.filter(x=>x[0]==='A').length,B:slots.filter(x=>x[0]==='B').length}
  const ready=['A','B'].filter(team=>have[team]===wants[team])
  return {slots,have,ready,idle:capacity-slots.length,
    held:slots.filter(x=>!ready.includes(x[0])).length}
}

export const policies={fixed:'固定配额',shared:'共享先到',borrow:'配额优先借用'}
const order=(a,b)=>a.arrival-b.arrival || (a.id<b.id?-1:a.id>b.id?1:0)
export function replay(jobs,policy,quotaA,delayB) {
  const quotas={A:quotaA,B:8-quotaA}
  const rows=jobs.map(job=>({...job,team:job.id[0],
    arrival:job.arrival+(job.id.startsWith('B')?delayB:0)})).sort(order)
  const pending={A:[],B:[]},frames=[]
  const allocated=rows.reduce((s,r)=>s+r.gpus*r.duration,0)
  // Independent of the event-driven Python implementation, sample every minute.
  const horizon=rows.at(-1).arrival+rows.reduce((s,r)=>s+r.duration,0)
  let finishedAt=0
  for(let t=0;t<horizon;t++){
    const used={A:0,B:0}
    for(const r of rows) {
      if(r.arrival===t) pending[r.team].push(r)
      if(r.end>t) used[r.team]+=r.gpus
    }
    const fits=r=>used[r.team]+r.gpus<=quotas[r.team]
    while(true){
      const heads=[pending.A[0],pending.B[0]].filter(r=>r && r.gpus<=8-used.A-used.B).sort(order)
      const preferred=heads.find(fits)
      const chosen=policy==='fixed'?preferred:policy==='borrow'?(preferred??heads[0]):heads[0]
      if(!chosen)break
      const job=pending[chosen.team].shift()
      job.start=t
      job.wait=t-job.arrival
      job.end=t+job.duration
      used[job.team]+=job.gpus
      finishedAt=Math.max(finishedAt,job.end)
    }
    frames.push({t,...used,queue:[...pending.A,...pending.B].sort(order).map(j=>j.id)})
    if(t+1>=finishedAt && rows.every(r=>r.end!==undefined))break
  }
  if(!rows.every(r=>r.end!==undefined))throw Error('unplaced job')
  const stats=team=>{
    const waits=rows.filter(r=>r.team===team).map(r=>r.wait)
    return {mean:waits.reduce((s,w)=>s+w,0)/(waits.length||1),max:Math.max(0,...waits)}
  }
  return {rows,frames,allocated,finish:finishedAt,occupancy:100*allocated/(8*finishedAt),A:stats('A'),B:stats('B')}
}

export function queueCsv(rows) {
  const keys=['id','arrival','gpus','duration','start','end','wait']
  return [keys.join(','),...rows.map(row=>keys.map(k=>row[k]).join(',')),''].join('\n')
}
