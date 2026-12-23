// Match DistributedSampler(shuffle=False), followed by per-rank BatchSampler.
export function samplePlan({size,ranks,batch,dropSampler,dropBatch}) {
  const perRank=(dropSampler ? Math.floor : Math.ceil)(size/ranks)
  const taken=dropBatch ? Math.floor(perRank/batch)*batch : perRank
  const visits=Array(size).fill(0)
  const lanes=Array.from({length:ranks},(_,r)=>{
    const batches=[]
    for(let i=0;i<perRank;i++){
      const pos=r+i*ranks, id=pos%size
      if(i%batch===0) batches.push([])
      batches.at(-1).push({id,pad:pos>=size,discard:i>=taken})
      if(i<taken) visits[id]++
    }
    return batches
  })
  const missed=visits.flatMap((n,i)=>n ? [] : [i])
  const unique=size-missed.length
  return {lanes,visits,missed,unique,repeats:taken*ranks-unique,used:taken*ranks,
    trimmed:Math.max(0,size-perRank*ranks),padded:Math.max(0,perRank*ranks-size),
    discarded:ranks*(perRank-taken)}
}

// A slot is freed when training takes a batch, not when it finishes computing.
export function queuePlan({depth,slow,compute}) {
  const rows=[]
  let end=0, wait=0
  for(let i=0;i<12;i++) {
    const start=Math.max(rows.at(-1)?.ready ?? 0,rows[i-depth]?.take ?? 0)
    const ready=start+(i===5 ? slow : 4)
    const take=Math.max(ready,end)
    rows.push({step:i+1,start,ready,take,end:take+compute,wait:take-end})
    wait+=take-end
    end=take+compute
  }
  return {rows,end,wait,busy:12*compute}
}

export function storagePlan({nodes,pack,bandwidth,iops}) {
  const goal=nodes*512, mib=goal/4, requests=goal/pack
  const byteRate=bandwidth*4, requestRate=iops*pack
  const limit=Math.min(byteRate,requestRate)
  const bottleneck=byteRate===requestRate ? '两者相同' : byteRate<requestRate ? '带宽' : '请求数'
  return {goal,mib,requests,byteRate,requestRate,limit,bottleneck,
    fullNodes:Math.floor(limit/512),coverage:Math.min(1,limit/goal)}
}

export function summarize(trace,workers,prefetch,trial=0) {
  const runs=trace.runs.filter(r=>r.workers===workers && r.prefetch===prefetch && (!trial||r.trial===trial))
  const rows=runs.flatMap(r=>r.rows.map(([first,wait,consumer],i)=>({
    workers,prefetch,trial:r.trial,step:i+1,first,samples:trace.batch,wait,consumer,total:wait+consumer
  })))
  const elapsed=rows.reduce((sum,r)=>sum+r.total,0)
  const wait=rows.reduce((sum,r)=>sum+r.wait,0)
  const samples=rows.length*trace.batch
  return {rows,elapsed,wait,samples,rate:1e9*samples/elapsed,share:100*wait/elapsed,
    warmup:runs.reduce((sum,r)=>sum+r.warmup_ns,0),peak:rows.reduce((a,b)=>a.wait>=b.wait?a:b)}
}

export function batchCsv(rows) {
  const fields='workers,prefetch,trial,step,first_id,samples,wait_ns,consumer_ns,total_ns'
  return [fields,...rows.map(r=>[r.workers,r.prefetch,r.trial,r.step,r.first,r.samples,r.wait,r.consumer,r.total].join(',')),''].join('\n')
}
