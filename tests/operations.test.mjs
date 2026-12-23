import test from 'node:test'
import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { place, serviceLevel, replay, compare, csv } from '../docs/.vitepress/theme/operations.mjs'

test('two GPUs must fit on the same node for a single Pod', () => {
  assert.equal(place(1,1,1).pending,1)
  assert.equal(place(2,0,1).pending,0)
  for (let a=0; a<=4; a++) for (let b=0; b<=4; b++) for (let n=1; n<=4; n++) {
    const result = place(a,b,n)
    assert.equal(result.placed,Math.min(n,Math.floor(a/2)+Math.floor(b/2)))
    assert.equal(result.placed+result.pending,n)
    for (const node of result.nodes) {
      assert.equal(node.used+node.assigned*2+node.idle,4)
      assert.ok(node.idle>=0)
    }
  }
})

test('failures consume SLO budget but do not enter the success histogram', () => {
  const standard = serviceLevel(1,95,4)
  assert.deepEqual(standard.cumulative,[28,58,83,92,96])
  assert.equal(standard.p95.toFixed(3),'1.911')
  assert.equal(standard.ratio,.83)
  assert.equal(standard.budget,5)
  assert.equal(standard.remaining,-12)
  const success = serviceLevel(2,95,0)
  assert.equal(success.p95,standard.p95)
  assert.equal(success.budget,4)
  assert.equal(success.remaining,0)
})

test('booting replicas are billed before they can serve and queues conserve requests', () => {
  const {rows,peakQueue} = replay(2)
  assert.equal(peakQueue,270)
  assert.deepEqual(rows.slice(2,7).map(r=>[r.ready,r.starting]),[[2,0],[2,1],[2,2],[3,1],[4,0]])
  for (const initial of [2,3,4]) for (let warmup=1; warmup<=4; warmup++) {
    for (let peak=90; peak<=300; peak+=30) {
      const run = replay(initial,0,warmup,peak)
      let previous = 0
      for (const r of run.rows) {
        assert.ok(r.ready+r.starting<=4)
        assert.equal(r.served,Math.min(r.capacity,previous+r.arrivals))
        assert.equal(r.queue,previous+r.arrivals-r.served)
        assert.equal(r.sameSlot,Math.max(0,r.served-previous))
        previous = r.queue
      }
      assert.equal(run.total,run.rows.reduce((n,r)=>n+r.served,0)+run.left)
    }
  }
})

test('choose the cheapest feasible plan, excluding unfinished queues', () => {
  const onTime = compare(0,3,95)
  assert.equal(onTime.best.id,0)
  assert.deepEqual(onTime.plans.map(p=>[p.good,p.bill]),[[660,1.65],[1080,1.85],[1260,2],[1260,1.5]])
  assert.equal(compare(1,3,95).best.id,4)
  assert.equal(compare(1,3,85).best.id,0)
  const late = compare(2,3,95)
  assert.equal(late.best.id,4)
  assert.equal(late.plans.at(-1).left,90)
  assert.equal(late.plans.at(-1).good,720)
  assert.equal(compare(2,3,55).best.id,3)
})

test('all exported rows agree with an independent Python FIFO replay', () => {
  for (const delay of [0,1,2]) for (const price of [1,3,20]) {
    const reference = execFileSync('python3',['-I','examples/production/replay.py',
      '--delay',String(delay*30),'--price',String(price),'--csv'],{encoding:'utf8'})
    assert.equal(csv(compare(delay,price,95).plans),reference.replaceAll('\r\n','\n'))
  }
})
