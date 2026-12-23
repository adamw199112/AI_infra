// Decimal kB and microseconds. One FIFO, constant rates, no feedback loop.
export function incast(senders, port, duration, capacity) {
  const input=senders*100/8, service=port/8
  const slope=Math.max(0,input-service)
  const peak=Math.min(duration*slope,capacity)
  const lost=duration*slope-peak
  const drain=peak/service
  const full=slope && duration*slope>=capacity ? capacity/slope : null
  const mark=peak>=128 ? 128/slope : null
  const queue=t=>t<=duration ? Math.min(t*slope,capacity) : Math.max(0,peak-(t-duration)*service)
  const end=duration+drain
  // Include the exact knee of the fluid curve even when it lies between two samples.
  const times=new Set([0,duration,end])
  if(full!==null) times.add(full)
  for(let t=1;t<end;t++) times.add(t)
  const points=Array.from(times).sort((a,b)=>a-b).map(t=>({t,kb:queue(t)}))
  return {input,service,peak,lost,drain,mark,full,end,points}
}

// Schedule one chunk at a time while respecting both resource and data dependencies.
export function pipeline(chunks, direct) {
  function path(stages) {
    const lanes=stages.map(([stage,rate])=>({stage,duration:2+16000/chunks/rate,blocks:[]}))
    for(let i=0;i<chunks;i++){
      let ready=0
      for(const lane of lanes) {
        const start=Math.max(ready,lane.blocks.at(-1)?.end ?? 0)
        ready=start+lane.duration
        lane.blocks.push({start,end:ready})
      }
    }
    return {lanes,total:lanes.at(-1).blocks.at(-1).end}
  }
  return {host:path([['D2H',25],['NET',20],['H2D',25]]),direct:path([['GDR',direct]])}
}

export const orders={
  contiguous:[0,1,2,3,4,5,6,7],
  pairs:[0,1,4,5,2,3,6,7],
  striped:[0,4,1,5,2,6,3,7]
}
export function ringLoad(order, mib, port) {
  const ranks=orders[order]
  const edges=ranks.map((from,i)=>{
    const to=ranks[(i+1)%ranks.length]
    return {from,to,cross:(from<4)!==(to<4)}
  })
  const cross=edges.filter(e=>e.cross).length
  const edgeMiB=mib*2*(ranks.length-1)/ranks.length
  const perNode=edgeMiB*cross/2
  return {ranks,edges,cross,edgeMiB,perNode,boundMs:perNode*2**20*8/(port*1e6)}
}

export function timeline(group) {
  const rows=group.ns.map(([a,b,c,d],i)=>{
    const gap=Math.abs(a-c)
    const tail=Math.max(b,d)-Math.max(a,c)
    const window=Math.max(b,d)-Math.min(a,c)
    return {i:i+1,bytes:group.bytes,late:group.late,a,b,c,d,gap,tail,window}
  })
  const median=key=>{
    const sorted=rows.map(row=>row[key]).sort((a,b)=>a-b)
    return (sorted[Math.floor((rows.length-1)/2)]+sorted[Math.floor(rows.length/2)])/2
  }
  return {rows,gap:median('gap'),tail:median('tail'),window:median('window')}
}

export function arrivalCsv(rows) {
  const header='round,bytes,delayed_rank,enter0_ns,exit0_ns,enter1_ns,exit1_ns,gap_ns,tail_ns,window_ns'
  return [header,...rows.map(r=>[r.i,r.bytes,r.late,r.a,r.b,r.c,r.d,r.gap,r.tail,r.window].join(',')),''].join('\n')
}
