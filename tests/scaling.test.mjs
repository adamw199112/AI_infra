import { test } from 'node:test'
import assert from 'node:assert/strict'
import { burst, contextCost, dispatch, routes, transfer } from '../docs/.vitepress/theme/scaling.mjs'

test('each token chooses two distinct experts and accepted assignments conserve traffic', ()=>{
  for(const pattern of Object.keys(routes)) for(const factor of [.5,.75,1,1.25,1.5,2]) for(const keep of [true,false]) {
    const batch = dispatch(pattern,factor,keep)
    assert.equal(batch.dropped+batch.traffic.flat().reduce((a,b)=>a+b),16)
    for (const queue of batch.experts) {
      assert.equal(queue.filter(t=>!t.dropped).length,keep?queue.length:Math.min(batch.capacity,queue.length))
    }
    for(const [a,b] of batch.tokens){
      assert.notEqual(a.expert,b.expert)
      assert.equal(a.weight+b.weight,1)
    }
  }
})

test('lessons 45–47 reproduce the hot expert, overflow order and cross-card bytes', ()=>{
  const skew = dispatch('skew',1,true)
  assert.deepEqual(skew.traffic,[[6,2],[3,5]])
  assert.deepEqual(skew.experts.map(q=>q.length),[6,3,3,4])
  assert.equal(skew.roundTripKiB,80)
  const clipped = dispatch('skew',1,false)
  assert.deepEqual(clipped.tokens.flat().filter(r=>r.dropped).map(r=>r.t),[4,5])
  assert.equal(clipped.roundTripKiB,48)
  assert.equal(dispatch('skew',1.5,false).dropped,0)
  for (const [pattern,bytes] of [['even',96],['local',0]]) {
    const {experts,roundTripKiB} = dispatch(pattern,1,false)
    assert.deepEqual(experts.map(q=>q.length),[4,4,4,4])
    assert.equal(roundTripKiB,bytes)
  }
})

test('causal window counts equal enumerated masks including the first and last queries', ()=>{
  for (const size of [1,2,7,16]) for (const width of [1,4,7,16,32]){
    let pairs = 0
    for(let i=0;i<size;i++) for(let j=0;j<size;j++) if(j<=i && i-j<width) pairs++
    assert.equal(contextCost(size,width,0).local,pairs)
    assert.equal(contextCost(size,width,32).pairRatio,1)
  }
  const mixed = contextCost(8192,1024,8)
  assert.equal(mixed.pairs,457224192)
  assert.equal(mixed.mib,352)
  assert.equal(mixed.fullMiB,1024)
  assert.equal(contextCost(8192,1024,0).mib,128)
})

test('lesson 52 separates wire time, overhead, prefix reuse and queueing', ()=>{
  const single = transfer(8192,25,2,60,0)
  assert.equal(single.gib,1)
  assert.equal(single.cost,42)
  assert.equal(single.net,18)
  assert.equal(single.threshold,1000/58)
  assert.equal(transfer(8192,25,2,60,.5).net,38)
  assert.equal(transfer(8192,25,2,60,1).cost,2)
  assert.equal(transfer(16384,25,2,60,0).net,-22)
  assert.equal(transfer(8192,25,2,2,0).threshold,Infinity)
  assert.deepEqual(burst(single.cost,60,8).map(r=>r.net),[18,-16,-50])
  assert.deepEqual(burst(single.cost,60,50).map(r=>r.wait),[0,0,0])
})
