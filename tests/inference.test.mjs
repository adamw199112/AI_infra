import { test } from 'node:test'
import assert from 'node:assert/strict'
import { quantize, sampleWeights, target, sampling, costs } from '../docs/.vitepress/theme/inference.mjs'

test('symmetric quantization handles ties, zero groups, storage and clipping bounds', ()=>{
  assert.deepEqual(quantize([7, -2.5, 1.5, 0],4,4).rows.map(r=>r.code), [7,-2,2,0])
  assert.equal(quantize([0,0],8,2).mse,0)
  for (const bits of [4,8]) for(const group of [2,4,8]) for(let i=0; i<=48; i++){
    const {bytes,rows,mse} = quantize([...sampleWeights,i/4],bits,group)
    assert.equal(bytes,bits+16/group)
    assert.ok(Number.isFinite(mse))
    for(const {error,scale,code} of rows){
      assert.ok(Math.abs(error) <= scale/2+1e-12)
      assert.ok(Math.abs(code) < 2**(bits-1))
    }
  }
})

test('accepted mass plus corrected residual equals target, including zero support', ()=>{
  for(let a=0; a<=20; a++) for(let b=0; b<=40; b++){
    const {total,accept,conditional} = sampling(a/20,b/40)
    assert.ok(accept>=0 && accept<=1)
    total.forEach((x,i)=>assert.ok(Math.abs(x-target[i])<1e-12))
    assert.ok(Math.abs(conditional.reduce((a,b)=>a+b,0)-(accept<1-1e-12?1:0))<1e-12)
  }
  assert.equal(sampling(.2,.625).accept,1)
  assert.equal(sampling(1,0).accept,.2)
})

test('draft model checks both probability endpoints and allows the baseline to win', ()=>{
  assert.equal(costs(1,0,0).best.output,9)
  assert.equal(costs(0,.1,.05).best.k,0)
  assert.equal(costs(.3,.7,.05).best.k,0)
  const {results} = costs(.8,.1,.05)
  assert.ok(Math.abs(results[4].speed-2.101)<1e-9)
  for(const {k,output} of results)assert.ok(Math.abs(output-(1-.8**(k+1))/.2)<1e-12)
})
