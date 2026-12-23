// Match Python round() at the half-way point, including negative values.
function roundEven(x) {
  const down = Math.floor(x)
  return x - down === .5 ? down + Math.abs(down % 2) : Math.round(x)
}

export const sampleWeights = [.15, -.4, .82, -1.1, .55, -.62, .26]

export function quantize(values, bits, group) {
  const limit = 2 ** (bits - 1) - 1
  const rows = []
  let bytes = 0
  for (let start=0; start<values.length; start+=group) {
    const slice = values.slice(start, start+group)
    const scale = Math.max(...slice.map(Math.abs)) / limit || 1
    // Charge two bytes per scale. Keep full precision in the displayed arithmetic.
    bytes += 2 + Math.ceil(bits * slice.length / 8)
    for (const x of slice) {
      const code = roundEven(x / scale)
      const restored = code * scale
      rows.push({ x, code, scale, restored, error:restored-x })
    }
  }
  const mse = rows.reduce((s,row)=>s+row.error**2, 0)/rows.length
  return {rows, bytes, mse}
}

export const target = [.2, .5, .3]
export function sampling(a, split) {
  const q = [a, (1-a)*split, (1-a)*(1-split)]
  const common = target.map((p,i)=>Math.min(p,q[i]))
  const accept = Math.min(1,common.reduce((x,y)=>x+y,0))
  const residual = target.map((p,i)=>Math.max(0,p-q[i]))
  const mass = residual.reduce((x,y)=>x+y,0)
  const conditional = residual.map(x=>mass>1e-12 ? x/mass : 0)
  const total = common.map((x,i)=>x+conditional[i]*(1-accept))
  return { q, common, accept, residual, conditional, total }
}

export function costs(probability, draft, overhead) {
  // Units: one target decode step. Width zero is the ordinary greedy baseline.
  const results = [{k:0, output:1, time:1, speed:1}]
  for (let k=1; k<=8; k++) {
    const output = 1 + probability * results[k-1].output
    const time = 1 + k*(draft + overhead)
    results.push({ k, output, time, speed:output/time })
  }
  const best = results.reduce((a,b)=>b.speed>a.speed+1e-12 ? b : a)
  return { results, best }
}
