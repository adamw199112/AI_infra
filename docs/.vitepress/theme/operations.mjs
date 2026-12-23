// Fixed lesson fixture: two four-GPU nodes, two GPUs per replica.
export function place(freeA, freeB, copies) {
  let pending = copies
  const nodes = [freeA, freeB].map(free=>{
    const assigned = Math.min(pending,Math.floor(free/2))
    pending -= assigned
    return {used:4-free, assigned, idle:free-assigned*2}
  })
  return { nodes, pending, placed:copies-pending, capacity:Math.floor(freeA/2)+Math.floor(freeB/2) }
}

export const limits = [.25,.5,1,2,Infinity]
export const samples = [[20,18,8,2,0],[8,12,17,7,4]]
export function serviceLevel(bound, target, failures) {
  let total = 0
  const cumulative = limits.map((_,i)=>total+=samples[0][i]+samples[1][i])
  const good = cumulative[limits.indexOf(bound)]
  const requests = total + failures
  const budget = requests - Math.ceil(requests*target/100)
  const ratio = good / requests
  // Classic histogram interpolation for the finite bucket containing rank 91.2.
  const rank = .95*total
  const bucket = cumulative.findIndex(c=>c>=rank)
  const low = limits[bucket-1], before = cumulative[bucket-1]
  const p95 = low + (limits[bucket]-low)*(rank-before)/(cumulative[bucket]-before)
  return { cumulative, total, requests, good, ratio, budget, remaining:budget-(requests-good), p95 }
}

export const policies = [
  {id:2,label:'从 2 扩容'}, {id:3,label:'从 3 扩容'},
  {id:4,label:'常驻 4 个'}, {id:0,label:'按计划预热'}
]

// Arrivals at the start of a 30 s slot. Capacity expires at its end.
// ID 0 reserves two extra replicas in slots 1–5 (two slots of warmup).
export function replay(id, delay=0, warmup=2, peak=210, price=3) {
  let queue = 0, ready = id, boot = []
  const rows = Array.from({length:10},(_,i)=>{
    const slot = i+1
    const arrivals = slot>=3+delay && slot<=5+delay ? peak : 90
    ready += boot.filter(s=>s===slot).length
    boot = boot.filter(s=>s>slot)
    const starting = id===0 ? (slot<3?2:0) : boot.length
    if (id===0) ready = slot>=3 && slot<=5 ? 4 : 2
    const capacity = 60*ready
    const sameSlot = Math.min(arrivals,Math.max(0,capacity-queue))
    const served = Math.min(queue+arrivals,capacity)
    queue += arrivals-served
    const launch = id!==0 && queue>0 && ready+starting<4
    if (launch) boot.push(slot+warmup+1)
    return {slot, arrivals, ready, starting, capacity, served, queue, sameSlot, launch}
  })
  const sum = key=>rows.reduce((n,r)=>n+r[key],0)
  const total = sum('arrivals'), good = sum('sameSlot')
  const slots = sum('ready')+sum('starting')
  const bill = slots*2*30*price/3600
  return {rows, total, good, slots, bill, unit:bill*1000/good, ratio:good/total,
          left:rows.at(-1).queue, peakQueue:Math.max(...rows.map(r=>r.queue))}
}

export function compare(delay, price, target) {
  const plans = policies.map(p=>({...p,...replay(p.id,delay,2,210,price)}))
  const best = plans.filter(p=>p.good*100>=target*p.total && !p.left)
    .sort((a,b)=>a.bill-b.bill || b.good-a.good)[0]
  return {plans,best}
}

export function csv(plans) {
  const keys = ['slot','arrivals','ready','starting','capacity','served','queue','sameSlot']
  return [
    ['policy',...keys,'slotCostCNY'].join(','),
    ...plans.flatMap(p=>p.rows.map(row=>[
      p.id,...keys.map(k=>row[k]),((row.ready+row.starting)*p.bill/p.slots).toFixed(6)
    ].join(',')))
  ].join('\n')+'\n'
}
