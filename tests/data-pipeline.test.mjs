import test from 'node:test'
import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { readFileSync } from 'node:fs'
import { samplePlan, queuePlan, storagePlan, summarize, batchCsv } from '../docs/.vitepress/theme/data-pipeline.mjs'

const run = (name,...args) => execFileSync('python3',
  ['-I','-S','examples/data/'+name+'.py',...args.map(String)],
  {cwd:new URL('../',import.meta.url),encoding:'utf8'})
const close = (actual,expected) => assert.ok(Math.abs(actual-expected)<1e-9,actual+' vs '+expected)

test('all 1296 sampler plans separate global padding and trimming from local tail batches', () => {
  for (let size=1;size<=36;size++) for (const ranks of [2,3,4]) for (const batch of [2,3,4]) {
    for (const dropSampler of [false,true]) for (const dropBatch of [false,true]) {
      const result = samplePlan({size,ranks,batch,dropSampler,dropBatch})
      // Materialize a single global stream, then deal its positions to the ranks.
      const ids = Array.from({length:size},(_,i)=>i)
      const stream = ids.map(id=>({id,pad:false}))
      if (dropSampler) stream.splice(size-size%ranks)
      else while (stream.length%ranks) stream.push({id:stream[stream.length-size].id,pad:true})
      const used = []
      const lanes = Array.from({length:ranks},(_,rank)=>{
        const local = stream.filter((_,i)=>i%ranks===rank)
        const batches = []
        while (local.length) {
          const group = local.splice(0,batch)
          const discard = dropBatch && group.length<batch
          if (!discard) used.push(...group.map(x=>x.id))
          batches.push(group.map(item=>({...item,discard})))
        }
        return batches
      })
      const unique = new Set(used)
      assert.deepEqual(result.lanes,lanes)
      assert.deepEqual(result.visits,ids.map(id=>used.filter(x=>x===id).length))
      assert.deepEqual(result.missed,ids.filter(id=>!unique.has(id)))
      assert.deepEqual([result.used,result.unique,result.repeats],[used.length,unique.size,used.length-unique.size])
      assert.equal(result.trimmed,dropSampler ? size%ranks : 0)
      assert.equal(result.padded,stream.filter(x=>x.pad).length)
      assert.equal(result.discarded,stream.length-used.length)
      assert.equal(size+result.padded,result.trimmed+result.discarded+result.used)
    }
  }
})

// A slot includes the in-flight producer task. The consumer releases it on take.
function simulateQueue(depth,slow,compute) {
  const pending = [], rows = []
  let produced=0, end=0, wait=0
  for (let ms=0;rows.length<12;ms++) {
    if (ms>=end && pending.length && pending[0].ready<=ms) {
      rows.push({...pending.shift(),take:ms,end:ms+compute,wait:ms-end})
      wait+=ms-end
      end=ms+compute
    }
    if (produced<12 && pending.length<depth && (!pending.length || pending.at(-1).ready<=ms)) {
      produced++
      pending.push({step:produced,start:ms,ready:ms+(produced===6 ? slow : 4)})
    }
  }
  return {rows,wait,end,busy:end-wait}
}

test('prefetch timing matches a millisecond FIFO simulation across all 162 schedules', () => {
  for (let depth=1;depth<=6;depth++) for (let slow=4;slow<=36;slow+=4) for (const compute of [4,8,12]) {
    const q = queuePlan({depth,slow,compute})
    assert.deepEqual(q,simulateQueue(depth,slow,compute))
    assert.equal(q.busy,12*compute)
  }
})

test('storage coverage uses the tighter time budget of bytes and requests', () => {
  for (const nodes of [1,2,4,8,16,32]) for (const pack of [1,4,16,64,256]) {
    for (const bandwidth of [1024,2048,4096]) for (const iops of [1024,2048,4096]) {
      const result = storagePlan({nodes,pack,bandwidth,iops})
      const samples = nodes*512
      const bytes = samples*256*1024
      const requests = Math.ceil(samples/pack)
      const transfer = bytes/(bandwidth*2**20), issue = requests/iops
      const seconds = Math.max(transfer,issue)
      assert.deepEqual([result.goal,result.mib,result.requests],[samples,bytes/2**20,requests])
      assert.deepEqual([result.byteRate,result.requestRate],[samples/transfer,samples/issue])
      assert.equal(result.limit,samples/seconds)
      assert.equal(result.fullNodes,Math.floor(nodes/seconds))
      assert.equal(result.coverage,Math.min(1,1/seconds))
      assert.equal(result.bottleneck,transfer===issue ? '两者相同' : transfer>issue ? '带宽' : '请求数')
    }
  }
})

test('432 measured batches agree with analyze.py for all 12 trials and four pooled exports', () => {
  const trace = JSON.parse(readFileSync(new URL('../docs/.vitepress/theme/loader-trace.json',import.meta.url),'utf8'))
  assert.deepEqual([trace.batch,trace.warmup,trace.steps,trace.trials,trace.runs.length],[4,4,36,3,12])
  let checked=0
  for (const [workers,prefetch] of [[0,null],[1,2],[2,1],[2,4]]) {
    const runs = trace.runs.filter(r=>r.workers===workers && r.prefetch===prefetch)
    assert.deepEqual(runs.map(r=>r.trial).sort(),[1,2,3])
    for (const trial of [1,2,3,0]) {
      const args = ['--csv','--workers',workers]
      if (prefetch!==null) args.push('--prefetch',prefetch)
      if (trial) args.push('--trial',trial)
      const summary = summarize(trace,workers,prefetch,trial)
      assert.equal(batchCsv(summary.rows),run('analyze',...args))
      const selected = trial ? runs.filter(r=>r.trial===trial) : runs
      const raw = selected.flatMap(r=>r.rows)
      assert.equal(raw.length,trial ? 36 : 108)
      if (trial) checked+=raw.length
      const wait = raw.reduce((sum,[,w])=>sum+w,0)
      const consumer = raw.reduce((sum,[,,c])=>sum+c,0)
      const elapsed = wait+consumer, samples = raw.length*trace.batch
      assert.deepEqual([summary.samples,summary.wait,summary.elapsed],[samples,wait,elapsed])
      assert.equal(summary.warmup,selected.reduce((sum,r)=>sum+r.warmup_ns,0))
      close(summary.share,wait/elapsed*100)
      close(summary.rate,samples/(elapsed/1e9))
      const peak = Math.max(...raw.map(([,w])=>w))
      assert.deepEqual(summary.peak,summary.rows[raw.findIndex(([,w])=>w===peak)])
    }
  }
  assert.equal(checked,432)
})

test('packed reads preserve variable-length payloads including a short final group', () => {
  for (const [samples,group] of [[1,16],[19,8],[256,16]]) {
    const rows = run('pack','--samples',samples,'--group',group).trim().split('\n').slice(1)
    const bytes = (Math.ceil(samples/2)*6+Math.floor(samples/2)*10)*1024
    assert.deepEqual(rows.map(line=>line.trim().split(/\s+/)),[
      ['files-sequential',samples,samples,0,bytes,'OK'],
      ['files-shuffled',samples,samples,0,bytes,'OK'],
      ['pack-sequential',1,Math.ceil(samples/group),0,bytes,'OK'],
      ['pack-shuffled',1,samples,samples,bytes,'OK']
    ].map(row=>row.map(String)))
  }
})
