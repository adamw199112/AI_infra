// Lesson 69 uses the TP → DP → PP ordering with no extra parallel dimensions.
export function mesh(tp, pp, rank, micro) {
  const dp = 16/(tp*pp)
  const ranks = Array.from({length:16}, (_,id)=>({
    id, node:Math.floor(id/8), t:id%tp, d:Math.floor(id/tp)%dp, p:Math.floor(id/(tp*dp))
  }))
  const curr = ranks[rank]
  const members = (a,b)=>ranks.filter(r=>r[a]===curr[a] && r[b]===curr[b]).map(r=>r.id)
  const groups = {TP:members('d','p'),DP:members('t','p'),PP:members('t','d')}
  return {dp,ranks,curr,groups,batch:dp*2*micro,bubble:(pp-1)/(micro+pp-1)}
}

// MiB. FP32 shards stay resident. One or two complete BF16 groups may coexist.
export function shards(world, layers, prefetch) {
  const resident = 8*64*16/world
  const full = layers*64*2
  const other = 1024
  const rows = Array.from({length:8/layers}, (_,i)=>{
    const next = prefetch && (i+1)*layers<8 ? full : 0
    return {first:i*layers+1,last:(i+1)*layers,next,total:resident+full+next+other}
  })
  return {resident,full,other,rows,peak:Math.max(...rows.map(r=>r.total))}
}

// This is a range check for a toy scalar, not a floating-point implementation.
export const peaks = [12,24,80,18,16,140,20,10]
export function scaler(initial, interval) {
  let scale=initial, streak=0, updates=0
  return peaks.map((peak,i)=>{
    const before = scale
    const product = peak*before
    const skip = product>65504
    if (skip) {
      scale /= 2
      streak = 0
    } else {
      updates++
      if (++streak === interval) {
        scale *= 2
        streak = 0
      }
    }
    return {attempt:i+1,peak,before,product,skip,scale,updates,streak}
  })
}

// At the time of failure only the newest scheduled checkpoint may be incomplete.
export function recovery(interval, failure, state) {
  const latest = Math.floor(failure/interval)*interval
  const saved = Math.max(0,latest-(state==='complete'?0:interval))
  const rows = Array.from({length:12},(_,i)=>{
    const step = i+1
    const action = step<=saved?'keep':step<=failure?'replay':'new'
    const status = step%interval || step>failure ? null : step===latest ? state : 'complete'
    return {step,first:i*8,last:i*8+7,action,status}
  })
  return {latest,saved,replay:failure-saved,rows,first:saved*8}
}

export function planCsv(rows) {
  return 'step,first_sample,last_sample,action\n'+rows.map(r=>[r.step,r.first,r.last,r.action].join(',')).join('\n')+'\n'
}
