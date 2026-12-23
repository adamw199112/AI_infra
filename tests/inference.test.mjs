import { test } from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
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

test('lessons 43 and 44 report the archived weight metrics and measured decode medians', ()=>{
  const read = file => readFileSync(new URL('../'+file, import.meta.url),'utf8')
  const {config,weights,decode} = JSON.parse(read('examples/inference/results.json'))
  const quality = read('docs/articles/quantization-benchmark.md')
  const speed = read('docs/articles/speculative-benchmark.md')
  assert.equal(weights.length,5)
  assert.equal(decode.length,6)
  assert.equal(weights[0].bytes,4*config.parameters)
  for (const row of weights) {
    const group = row.group==='-' ? '' : row.group==='row' ? ' 逐行' : ' 组长 '+row.group
    const label = row.bits===32 ? 'FP32' : 'INT'+row.bits+group
    const pct = x=>(100*x).toFixed(2)+'%'
    const cells = [label,(row.bytes/1024).toFixed(2),Math.exp(row.nll).toFixed(4),
                   pct(row.accuracy),pct(row.agreement)]
    assert.ok(quality.includes('|'+cells.join('|')+'|'),label)
  }
  const names = {base:'常规解码',plus_one:'固定加一',delta:'差值外推'}
  for (const row of decode) {
    assert.equal(row.calls+row.accepted,decode[0].calls)
    assert.ok(row.accepted<=row.proposed && row.proposed<=row.calls*row.k)
    const times = [...row.samples_ms].sort((a,b)=>a-b)
    assert.equal(times.length,config.repeats)
    const median = (times[Math.floor((times.length-1)/2)]+times[Math.floor(times.length/2)])/2
    assert.equal(median,row.median_ms)
    const ratio = decode[0].median_ms/median
    assert.equal(ratio,row.speedup)
    const accepted = row.k ? row.accepted+' / '+row.proposed : '—'
    const cells = [names[row.method],row.k,accepted,row.calls,median.toFixed(2),ratio.toFixed(2)+'×']
    assert.ok(speed.includes('|'+cells.join('|')+'|'),cells.join(' '))
  }
})
