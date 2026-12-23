import test from 'node:test'
import assert from 'node:assert/strict'
import { execFileSync, spawnSync } from 'node:child_process'
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { incast, pipeline, ringLoad, timeline, arrivalCsv } from '../docs/.vitepress/theme/network.mjs'

const read = path => readFileSync(new URL('../'+path,import.meta.url),'utf8')
const cli = (script,...args) => ['-I','-S','examples/network/'+script+'.py',...args.map(String)]
const run = (...args) => execFileSync('python3',cli(...args),{encoding:'utf8'})
const close = (actual,expected) => assert.ok(Math.abs(actual-expected)<1e-9,actual+' vs '+expected)

test('incast conserves bytes at every microsecond and retains fractional fill and drain times', () => {
  for (let senders=1; senders<=8; senders++) for (const port of [100,200,400]) {
    for (let duration=1; duration<=16; duration++) for (const capacity of [64,128,256,512]) {
      const q = incast(senders,port,duration,capacity)
      const input = senders*12.5, service = port/8
      assert.deepEqual([q.input,q.service],[input,service])
      const samples = new Map(q.points.map(({t,kb})=>[t,kb]))
      assert.equal(samples.get(0),0)
      let queue=0, sent=0, lost=0, peak=0
      for (let t=1; t<=duration || queue>0; t++) {
        const available = queue+(t<=duration ? input : 0)
        const outgoing = Math.min(available,service)
        sent += outgoing
        queue = Math.min(capacity,available-outgoing)
        lost += available-outgoing-queue
        peak = Math.max(queue,peak)
        assert.equal(sent+lost+queue,Math.min(t,duration)*input)
        // The continuous curve ends as soon as the final partial tick has drained.
        if (t<=q.end) assert.equal(samples.get(t),queue)
        else assert.equal(queue,0)
      }
      assert.deepEqual([q.peak,q.lost,q.drain,q.end],[peak,lost,peak/service,duration+peak/service])
      assert.equal(q.mark,peak>=128 ? 128/(input-service) : null)
      assert.equal(q.full,peak===capacity ? capacity/(input-service) : null)
      if (q.full!==null) close(samples.get(q.full),capacity)
      assert.equal(q.points.at(-1).t,q.end)
      close(samples.get(q.end),0)
      for (const [i,{t,kb}] of q.points.entries()) {
        assert.ok(kb>=0 && kb<=capacity)
        if (i) assert.ok(t>q.points[i-1].t)
      }
    }
  }
})

test('all 14 host and direct schedules match the rational Python replay to six decimal places', () => {
  for (const n of [1,2,4,8,16,32,64]) for (const rate of [12,20]) {
    const plan = pipeline(n,rate)
    close(plan.host.total,804+2*n+1280/n)
    close(plan.direct.total,2*n+16000/rate)
    const lines = ['path,chunk,stage,start_us,end_us']
    for (const path of ['host','direct']) {
      const {lanes,total} = plan[path]
      assert.deepEqual(lanes.map(l=>l.stage),path==='host' ? ['D2H','NET','H2D'] : ['GDR'])
      for (const lane of lanes) assert.equal(lane.blocks.length,n)
      for (let i=0; i<n; i++) for (const lane of lanes) {
        const {start,end} = lane.blocks[i]
        close(end-start,lane.duration)
        lines.push([path,i+1,lane.stage,start.toFixed(6),end.toFixed(6)].join(','))
      }
      assert.equal(lanes.at(-1).blocks.at(-1).end,total)
    }
    assert.equal(run('pipeline','--chunks',n,'--direct',rate,'--csv'),lines.join('\n')+'\n')
  }
})

test('a closed ring has balanced cross-host traffic and one full-duplex egress bound per host', () => {
  for (const [order,cross] of [['contiguous',2],['pairs',4],['striped',8]]) {
    for (const size of [8,32,64,128,256]) for (const port of [100,200,400]) {
      const ring = ringLoad(order,size,port)
      assert.deepEqual([...ring.ranks].sort(),[0,1,2,3,4,5,6,7])
      assert.equal(ring.edges.length,8)
      assert.equal(ring.edgeMiB,14*size/8)
      assert.equal(ring.cross,cross)
      const sent = [0,0]
      for (const [i,edge] of ring.edges.entries()) {
        const from = ring.ranks[i], to = ring.ranks[(i+1)%8]
        const host = Math.floor(from/4)
        assert.deepEqual(edge,{from,to,cross:host!==Math.floor(to/4)})
        if (edge.cross) sent[host]+=ring.edgeMiB
      }
      assert.deepEqual(sent,[ring.perNode,ring.perNode])
      assert.equal(ring.perNode,ring.edgeMiB*cross/2)
      close(ring.boundMs,Math.max(...sent)*2**20*8/(port*1e9)*1000)
    }
  }
})

test('each Gloo round decomposes into arrival gap and tail, with independent column medians', () => {
  const trace = JSON.parse(read('docs/.vitepress/theme/gloo-trace.json'))
  assert.deepEqual([trace.backend,trace.ranks,trace.rounds,trace.groups.length],['gloo',2,15,9])
  const medians = run('arrival').trim().split('\n').slice(1)
  assert.equal(medians.length,9)
  for (const bytes of [4096,262144,4194304]) for (const late of [-1,0,1]) {
    const group = trace.groups.find(g=>g.bytes===bytes && g.late===late)
    assert.ok(group)
    const result = timeline(group)
    assert.equal(result.rows.length,trace.rounds)
    for (const [i,row] of result.rows.entries()) {
      const {a,b,c,d,gap,tail,window} = row
      assert.deepEqual([row.i,row.bytes,row.late],[i+1,bytes,late])
      assert.deepEqual([a,b,c,d],group.ns[i])
      assert.equal(Math.min(a,c),0)
      assert.ok(Math.min(b,d)>=Math.max(a,c))
      assert.equal(gap,Math.max(a,c))
      assert.equal(tail,Math.max(b,d)-gap)
      assert.equal(window,Math.max(b,d))
      assert.equal(window,gap+tail)
    }
    const summary = ['gap','tail','window'].map(k=>(result[k]/1000).toFixed(3))
    assert.ok(medians.includes([bytes,late,...summary].join(' ')))
    const csv = run('arrival','--bytes',bytes,'--late',late,'--csv')
    assert.equal(arrivalCsv(result.rows),csv)
  }
})

test('the nccl-tests reader checks both modes and accepts the rounded synthetic measurements', () => {
  const [label,header,...rows] = run('read_nccl').trim().split('\n')
  assert.match(label,/合成样本/)
  assert.match(header,/8 ranks/)
  assert.deepEqual(rows.map(line=>line.trim().replace(/\s+/g,' ')),[
    '4096 out-of-place 20.00 0.20 / 0.36', '4096 in-place 19.00 0.22 / 0.38',
    '524288 out-of-place 80.00 6.55 / 11.47', '524288 in-place 82.00 6.39 / 11.19',
    '67108864 out-of-place 6553.60 10.24 / 17.92', '67108864 in-place 6400.00 10.49 / 18.35'
  ])
})

test('the nccl-tests CLI rejects invalid reports without printing partial results', t => {
  const sample = read('examples/network/nccl-sample.txt')
  const dir = mkdtempSync(join(tmpdir(),'ai-infra-nccl-'))
  t.after(()=>rmSync(dir,{recursive:true,force:true}))
  const file = join(dir,'malformed.txt')
  for (const [pattern,replacement,reason] of [
    [/validation: 1/,'validation: 0',/校验/],
    [/0\.36\s+0/,'0.36 1',/out-of-place.*#wrong/],
    [/18\.35\s+0/,'18.35 N/A',/in-place.*#wrong/],
    [/6\.55/,'nan',/数值/],
    [/11\.19/,'12.19',/in-place.*带宽/],
    [/6553\.60/,'0.00',/时间/],
    [/131072/,'131071',/count/],
    [/^ *524288 .*$/m,'',/缺行/],
    [/^ *67108864 .*$/m,'',/末尾/],
    [/^# Collective test concluded.*$/m,'',/结束标记/]
  ]) {
    const changed = sample.replace(pattern,replacement)
    assert.notEqual(changed,sample)
    writeFileSync(file,changed)
    const result = spawnSync('python3',cli('read_nccl',file),{encoding:'utf8'})
    assert.equal(result.status,2)
    assert.equal(result.stdout,'')
    assert.match(result.stderr,reason)
  }
})
