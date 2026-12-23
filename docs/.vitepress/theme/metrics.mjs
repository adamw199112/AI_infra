const GiB = 2 ** 30
/** For dense decoders with uniform, full attention and no prefix sharing. */
export function estimate({ params, bits, layers, heads, dim, tokens, batch, bytes, extra, budget }) {
  const weights = params * 1e9 * bits / 8 / GiB
  const perToken = 2 * layers * heads * dim * bytes
  const cache = perToken * batch * tokens / GiB
  const total = weights + cache + extra
  return { weights, cache, total, perToken, free:budget-total, max:Math.max(0,Math.floor((budget - weights - extra) / (cache / batch))) }
}

export function roofline({peak, bandwidth, intensity}) {
  // TFLOP/s and TB/s are decimal SI units.
  const ridge = peak / bandwidth
  return {ridge, bound:Math.min(peak, bandwidth * intensity),
    reason: Math.abs(intensity-ridge)<1e-8 ? '位于拐点' : intensity<ridge ? '受带宽限制' : '受算力限制'}
}
export function valid(values, fields) {
  return Object.entries(fields).every(([key, [,min,max,integer]]) => {
    const n = values[key]
    return typeof n === 'number' && n>=min && n<=max && (!integer || Number.isInteger(n))
  })
}
