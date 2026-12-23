import test from 'node:test'
import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { fileURLToPath } from 'node:url'
import { mesh, shards, scaler, recovery, planCsv } from '../docs/.vitepress/theme/training.mjs'

test('TP, DP and PP groups vary only one coordinate in TP-first rank order', () => {
  const example = mesh(2,2,5,4)
  assert.deepEqual(example.groups,{TP:[4,5], DP:[1,3,5,7], PP:[5,13]})
  assert.equal(example.batch,32)
  assert.equal(example.bubble,0.2)
  for (const tp of [1,2,4]) for (const pp of [1,2,4]) {
    const dp = 16/(tp*pp)
    const id = (t,d,p) => t+tp*(d+dp*p)
    const ids = n => Array.from({length:n},(_,i)=>i)
    for (const p of ids(pp)) for (const d of ids(dp)) for (const t of ids(tp)) {
      const rank = id(t,d,p)
      const result = mesh(tp,pp,rank,4)
      assert.equal(result.dp,dp)
      assert.equal(result.ranks.length,16)
      assert.deepEqual(result.curr,{id:rank,node:rank<8?0:1,t,d,p})
      assert.deepEqual(result.groups.TP,ids(tp).map(i=>id(i,d,p)))
      assert.deepEqual(result.groups.DP,ids(dp).map(i=>id(t,i,p)))
      assert.deepEqual(result.groups.PP,ids(pp).map(i=>id(t,d,i)))
    }
    for (let m=1; m<=16; m++) {
      const {batch,bubble} = mesh(tp,pp,0,m)
      const slots = 2*(m+pp-1)
      assert.equal(batch,2*m*dp)
      assert.equal(bubble,(slots-2*m)/slots)
    }
  }
})

test('FSDP prefetch only overlaps adjacent groups and never outlives the final group', () => {
  const example = shards(4,2,true)
  assert.deepEqual([example.resident,example.full,example.peak],[2048,256,3584])
  assert.deepEqual(example.rows.map(r=>r.total),[3584,3584,3584,3328])
  for (const world of [2,4,8]) for (const layers of [1,2,4,8]) {
    const serial = shards(world,layers,false)
    const prefetched = shards(world,layers,true)
    assert.equal(serial.resident*world,8192)
    assert.equal(serial.other,1024)
    assert.equal(serial.full,128*layers)
    assert.equal(serial.rows.length,8/layers)
    assert.equal(prefetched.rows.length,serial.rows.length)
    const base = serial.resident+serial.other+serial.full
    assert.equal(serial.peak,base)
    assert.equal(prefetched.peak,layers===8 ? base : base+serial.full)
    for (const [i,row] of serial.rows.entries()) {
      assert.deepEqual(row,{first:1+i*layers,last:(i+1)*layers,next:0,total:base})
      const next = row.last===8 ? 0 : serial.full
      assert.deepEqual(prefetched.rows[i],{...row,next,total:base+next})
    }
  }
})

test('loss scaling grows after consecutive updates, skips overflows and resets the streak', () => {
  const rows = scaler(512,2)
  assert.deepEqual(rows.map(r=>r.peak),[12,24,80,18,16,140,20,10])
  assert.deepEqual(rows.filter(r=>r.skip).map(r=>r.attempt),[3,6])
  assert.deepEqual(rows.map(r=>r.scale),[512,1024,512,512,1024,512,512,1024])
  assert.deepEqual(rows.map(r=>r.updates),[1,2,2,3,4,4,5,6])
  assert.deepEqual(rows.map(r=>r.streak),[1,0,0,1,0,0,1,0])
  assert.equal(scaler(128,4).at(-1).updates,8)
  assert.equal(scaler(65504/12,1)[0].skip,false)
  assert.equal(scaler(65505/12,1)[0].skip,true)
  for (const initial of [128,256,512,1024]) for (const interval of [1,2,3,4]) {
    const run = scaler(initial,interval)
    for (const [i,r] of run.entries()) {
      const prev = run[i-1] ?? {scale:initial,streak:0,updates:0}
      assert.equal(r.before,prev.scale)
      assert.equal(r.product,r.before*r.peak)
      assert.equal(r.skip,r.product>65504)
      assert.equal(r.updates,prev.updates+Number(!r.skip))
      assert.equal(r.streak,r.skip ? 0 : (prev.streak+1)%interval)
      assert.equal(r.scale/r.before,r.skip ? 0.5 : r.streak===0 ? 2 : 1)
    }
  }
})

test('only a complete checkpoint can advance the sample cursor', () => {
  for (const interval of [2,3,4,6]) for (let failure=1; failure<12; failure++) {
    for (const state of ['complete','pending','missing']) {
      const plan = recovery(interval,failure,state)
      const checkpoints = []
      for (let i=interval; i<=failure; i+=interval) checkpoints.push(i)
      assert.equal(plan.latest,checkpoints.at(-1) ?? 0)
      if (state!=='complete') checkpoints.pop()
      const saved = checkpoints.at(-1) ?? 0
      assert.equal(plan.saved,saved)
      assert.equal(plan.replay,failure-saved)
      assert.equal(plan.first,saved*8)
      assert.equal(plan.rows.length,12)
      for (const [i,r] of plan.rows.entries()) {
        assert.deepEqual([r.step,r.first,r.last],[i+1,i*8,i*8+7])
        assert.equal(r.action,i<saved ? 'keep' : i<failure ? 'replay' : 'new')
        assert.equal(r.status,checkpoints.includes(i+1) ? 'complete' : i+1===plan.latest ? state : null)
      }
    }
  }
})

test('recovery CSV agrees with restart.py for success, missing rank, missing commit and early failure', () => {
  const script = fileURLToPath(new URL('../examples/training/restart.py', import.meta.url))
  for (const [interval,failure,state,saved] of [
    [4,10,'complete',8], [4,10,'missing',4], [4,10,'pending',4], [6,5,'complete',0]
  ]) {
    const plan = recovery(interval,failure,state)
    assert.equal(plan.saved,saved)
    const csv = execFileSync('python3',['-I','-S',script,'--csv',
      '--interval',String(interval),'--failure',String(failure),'--state',state],{encoding:'utf8'})
    assert.equal(planCsv(plan.rows),csv)
  }
})
