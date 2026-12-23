// First warp, first iteration of a 32x8 block over a 32x32 tile.
// Host and device addresses are aligned. All offsets are FP32 word indices.
export const kernels = [
  {name:'朴素转置', pitch:0, duration:160},
  {name:'分块 32', pitch:32, duration:80},
  {name:'填充 33', pitch:33, duration:40}
]

export function transpose(pitch, last=false) {
  const row = last ? 992 : 0
  const lanes = Array.from({length:32}, (_,lane)=>{
    const r = row + (pitch ? lane : 0)
    const c = pitch ? 0 : lane
    const word = c*1000 + r
    const active = r < 1000
    return {lane,r,c,word,active,sector:Math.floor(word/8),bank:pitch ? lane*pitch%32 : null}
  })
  const active = lanes.filter(l=>l.active)
  const banks = Array.from({length:32}, (_,b)=>active.filter(l=>l.bank===b).length)
  const sectors = new Set(active.map(l=>l.sector)).size
  return {lanes, count:active.length, banks, conflict:Math.max(...banks), sectors,
          useful:active.length/(8*sectors)}
}

// For a single K slice of a 5x4 output grid. The final group can be shorter.
export function grouped(group, start=0, size=4) {
  const tiles = Array.from({length:20}, (_,pid)=>{
    const first = Math.floor(pid/(group*4))*group
    const height = Math.min(group,5-first)
    const local = pid % (group*4)
    return {pid, row:first+local%height, col:Math.floor(local/height),
            active:pid>=start && pid<start+size}
  })
  const selected = tiles.filter(t=>t.active)
  const rows = [...new Set(selected.map(t=>t.row))]
  const cols = [...new Set(selected.map(t=>t.col))]
  const grid = [...tiles].sort((a,b)=>a.row-b.row || a.col-b.col)
  return {selected, rows, cols, grid, blocks:rows.length+cols.length}
}

// Synthetic dependencies, in microseconds. This is not a recorded trace.
export function trace(submit=120, parallel=240) {
  const start = Math.max(80,submit)
  const paths = kernels.map(k=>{
    const finish = start+k.duration
    const join = Math.max(parallel,finish)
    return {...k,start,finish,join,step:join+20,wait:join-finish}
  })
  return paths.map(p=>({...p,saved:paths[0].step-p.step}))
}

export function overlap(bucket, latency=200, lag=0) {
  let free = 0
  const rows = Array.from({length:6/bucket}, (_,i)=>{
    const ready = (i+1)*bucket*1000+lag
    const start = Math.max(ready,free)
    free = start+latency+600*bucket
    return {bucket:i+1,ready,start,end:free}
  })
  const backward = 6000+lag
  return {bucket,rows,backward,communication:rows.length*latency+3600,
          tail:free-backward, step:free}
}

export function bucketCsv(rows) {
  return 'bucket,ready_us,start_us,end_us\n'+
    rows.map(r=>[r.bucket,r.ready,r.start,r.end].join(',')).join('\n')+'\n'
}
