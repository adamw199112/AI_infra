// One batch, four experts. Each token's two selections are ordered by weight.
export const routes = {
  skew: [[0,1],[0,2],[0,1],[0,3],[0,2],[0,3],[2,3],[1,3]],
  even: [[0,1],[0,2],[1,3],[0,3],[2,1],[2,3],[0,2],[1,3]],
  local: [[0,1],[0,1],[1,0],[1,0],[2,3],[2,3],[3,2],[3,2]]
}

export function dispatch(pattern, factor, dropless) {
  const requests = routes[pattern]
  const capacity = Math.ceil(factor * requests.length * 2 / 4)
  const experts = Array.from({length:4}, () => [])
  const traffic = [[0,0], [0,0]]
  const tokens = requests.map((pair,t) => pair.map((expert,i) => {
    const from = Math.floor(t/4), to = Math.floor(expert/2)
    const dropped = !dropless && experts[expert].length >= capacity
    const item = { t, expert, weight:i ? .25 : .75, from, to, dropped }
    experts[expert].push(item)
    if (!dropped) traffic[from][to]++
    return item
  }))
  const remote = traffic[0][1] + traffic[1][0]
  const dropped = tokens.flat().filter(x=>x.dropped).length
  return { capacity, tokens, experts, dropped, traffic, remote, roundTripKiB:remote*2*4096*2/1024 }
}

// One sequence, BF16 K and V, 8 heads of 128 channels, 32 layers.
const layerBytes = 2*8*128*2
export function contextCost(length, width, globalLayers) {
  const window = Math.min(width,length)
  const full = length*(length+1)/2
  const local = window*(window+1)/2 + (length-window)*window
  const slots = globalLayers*length + (32-globalLayers)*window
  const pairs = globalLayers*full + (32-globalLayers)*local
  return { window, full, local, pairs, pairRatio:pairs/(32*full),
           mib:slots*layerBytes/2**20, fullMiB:length*32*layerBytes/2**20 }
}

export function transfer(length, bandwidth, fixedMs, savingMs, reuse) {
  const missing = length * (1-reuse)
  const gib = missing * layerBytes * 32 / 2**30
  const wireMs = 1000*gib/bandwidth
  const cost = fixedMs + wireMs
  const threshold = savingMs > fixedMs ? 1000*gib/(savingMs-fixedMs) : Infinity
  return { missing, gib, wireMs, cost, threshold, net:savingMs-cost }
}

// Three identical requests sharing one serial handoff channel (lesson 52).
export function burst(cost, savingMs, gapMs) {
  let free = 0
  return [0,1,2].map(i=>{
    const ready = i * gapMs
    const start = Math.max(ready, free)
    free = start + cost
    return { ready, start, end:free, wait:start-ready, net:savingMs-(free-ready) }
  })
}
