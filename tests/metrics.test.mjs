import test from 'node:test'
import assert from 'node:assert/strict'
import { estimate, valid, roofline } from '../docs/.vitepress/theme/metrics.mjs'

const baseline={ params:7, bits:16, layers:32, heads:32, dim:128, tokens:4096, batch:1, bytes:2, extra:2, budget:24 }
test('7B example and limits for equal-length requests', ()=>{
  const result = estimate(baseline)
  assert.equal(result.perToken, 524288)
  assert.equal(result.weights,14e9/2**30)
  assert.equal(result.total.toFixed(2),'17.04')
  assert.equal(result.max,4)
  assert.ok(estimate({...baseline,batch:5}).free<0)
  assert.equal(estimate({...baseline,budget:12}).max,0)
})
test('GQA, MQA and quantized weights',()=>{
  assert.equal(estimate({...baseline,heads:8}).max,17)
  assert.equal(estimate({...baseline,heads:8,tokens:8192,batch:8}).cache,8)
  assert.equal(estimate({...baseline,heads:1}).cache,1/16)
  assert.equal(estimate({...baseline,bytes:1}).cache,1)
  assert.equal(estimate({...baseline,bits:4}).cache,2)
  assert.equal(estimate({...baseline,bits:4}).weights,3.5e9/2**30)
})
test('roofline bandwidth, ridge and compute cases',()=>{
  const run=intensity=>roofline({peak:120,bandwidth:2,intensity})
  assert.deepEqual(run(20),{ridge:60,bound:40,reason:'受带宽限制'})
  assert.equal(run(60).reason,'位于拐点')
  assert.equal(run(80).bound,120)
  assert.equal(run(80).reason,'受算力限制')
})
test('input guards reject non-numeric, fractional and out-of-bounds values',()=>{
  const fields={batch:['并发',1,65536,true]}
  for(const batch of ['',0,-1,1.1,Infinity,NaN,65537]) assert.equal(valid({batch},fields),false)
  assert.ok(valid({batch:65536},fields))
})
