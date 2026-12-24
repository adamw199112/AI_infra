import test from 'node:test'
import assert from 'node:assert/strict'
import { execFileSync, spawnSync } from 'node:child_process'
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import {
  supervision, memoryBudget, dpo, relativeRewards, generate, pipeline, traceCsv
} from '../docs/.vitepress/theme/post-training.mjs'

const root = new URL('../',import.meta.url)
const trace = JSON.parse(readFileSync(new URL('docs/.vitepress/theme/rollouts.json',root),'utf8'))
const script = 'examples/post_training/replay.py'
const opts = {cwd:root,encoding:'utf8'}
const flags = ['-I','-B','-S']
const cli = (...args) => execFileSync('python3',[...flags,script,...args],opts)
const sum = xs => xs.reduce((s,x)=>s+x,0)
const close = (x,y) => assert.ok(Math.abs(x-y)<1e-9,x+' vs '+y)
const bool = [false,true], sizes = [2,4,8], splits = [2,4,6]

test('all 48 supervision settings keep target alignment, segment positions and attention distinct', () => {
  for (const layout of ['single','padded','packed']) for (const full of bool) for (const eos of bool)
    for (const isolate of bool) for (const resetPos of bool) {
      const {tokens,cells,targets,leaks} = supervision({layout,full,eos,isolate,resetPos})
      const packed = layout==='packed', single = layout==='single'
      const A = ['开始','用户','问题','助手','甲','乙','结束']
      const B = ['开始','用户','问题','助手','乙','结束']
      if (!packed) { A.push('填充'); B.push('填充','填充') }
      const words = single ? A : A.concat(B)
      const cross = packed && !isolate
      assert.deepEqual(tokens.map(t=>t.word),words)
      assert.equal(cells.length,words.length)
      assert.equal(leaks,cross ? 42 : 0)
      assert.equal(targets,(single ? (full?5:2) : (full?9:3))+(eos ? (single?1:2) : 0))
      for (const [i,t] of tokens.entries()) {
        const d = Number(i>=A.length), pad = t.word==='填充'
        const pos = d && (!packed || resetPos) ? i-A.length : i
        const target = !pad && t.word!=='开始' && (t.word==='结束' ? eos : full || ['甲','乙'].includes(t.word))
        assert.deepEqual(t,{word:words[i],pad,target,d,index:i,pos})
        if (target) assert.equal(tokens[i-1].d,d)
        assert.deepEqual(cells[i],words.map((word,j)=>{
          if (pad || word==='填充' || j>i) return 0
          return d && j<A.length ? (cross?2:0) : 1
        }))
      }
    }
})

test('adapter state scales with trainable matrices while activations span all 32 layers', () => {
  const MiB = 2**20
  for (const rank of [4,8,16,32,64,128]) for (const layers of [4,8,16,24,32])
    for (const length of [512,1024,2048,4096,8192]) for (const quantized of bool) {
      const count = 4*4096*rank*layers
      const base = quantized ? [3500000000,218750000] : [14000000000,0]
      const parts = [...base,count*(2+2+4+4+4),2*MiB*length,quantized?32*MiB:0]
      assert.deepEqual(memoryBudget(rank,layers,length,quantized),{count,parts,total:sum(parts)})
    }
  assert.equal(memoryBudget(16,32,2048,false).count,8388608)
})

test('swapping the DPO pair reverses the margin and caching changes only online token count', () => {
  for (const beta of [0,0.05,0.1,0.2,0.5,1]) for (const reverse of bool) {
    const result = dpo(beta,reverse,false)
    assert.equal(result.margin,reverse?-2:2)
    close(result.loss,-Math.log(1/(1+Math.exp(-beta*result.margin))))
    close(dpo(beta,!reverse,false).loss-result.loss,beta*result.margin)
    assert.equal(result.online,68)
    assert.deepEqual(dpo(beta,reverse,true),{...result,online:34})
  }
})

test('binary reward groups use population variance and return finite zeros for ties', () => {
  for (const size of sizes) for (let mask=0;mask<2**size;mask++) {
    const rewards = Array.from({length:size},(_,i)=>(mask>>i)&1)
    const {avg,sigma,advantages} = relativeRewards(rewards)
    const ones = sum(rewards), zeros = size-ones
    close(avg,ones/size)
    close(sigma,Math.sqrt(ones*zeros)/size)
    if (!ones || !zeros) assert.deepEqual(advantages,Array(size).fill(0))
    else {
      close(sum(advantages),0)
      close(sum(advantages.map(a=>a*a)),size)
      rewards.forEach((r,i)=>close(advantages[i],r?Math.sqrt(zeros/ones):-Math.sqrt(ones/zeros)))
    }
  }
})

test('generation matches a per-second dispatch loop, including simultaneous GPU releases', () => {
  for (const groups of trace) for (const cards of splits) for (const size of sizes) {
    const g = generate(groups,size,cards)
    const loads = Array(cards).fill(0)
    const pending = groups.flatMap(p=>p.seconds.slice(0,size).map((duration,i)=>({duration,reward:p.rewards[i]})))
    const jobs = []
    for (let t=0;pending.length;t++) for (let gpu=0;gpu<cards && pending.length;gpu++) {
      if (loads[gpu]>t) continue
      const {duration,reward} = pending.shift()
      loads[gpu] = t+duration
      jobs.push({start:t,gpu,duration,end:t+duration,reward})
    }
    assert.deepEqual(g.loads,loads)
    assert.equal(g.seconds,Math.max(...loads))
    for (const [i,prompt] of g.prompts.entries()) {
      assert.deepEqual(prompt.jobs,jobs.slice(i*size,(i+1)*size))
      assert.deepEqual(prompt.advantages,relativeRewards(groups[i].rewards.slice(0,size)).advantages)
    }
  }
})

// Reuse one isolated interpreter and the Python implementation's own CSV schema.
function pythonExports(cases) {
  const code = `
import csv, io, json, runpy, sys
mod = runpy.run_path(sys.argv[1])
trace = mod["read_trace"](mod["TRACE"], 8)
for config in json.load(sys.stdin):
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=mod["FIELDS"], lineterminator="\\n")
    writer.writeheader()
    writer.writerows(mod["replay"](trace, **config))
    print(json.dumps(out.getvalue()))
`
  const output = execFileSync('python3',[...flags,'-c',code,script],
    {...opts,input:JSON.stringify(cases),maxBuffer:4*1024*1024})
  return output.trimEnd().split('\n').map(line=>JSON.parse(line))
}

test('2025 replay configurations match Python CSV and conserve completions and policy versions', () => {
  const cases = []
  for (const cards of splits) for (const size of sizes) for (const interval of [1,2,3])
    for (let sync=0;sync<=24;sync++) for (const limit of [0,1,2]) cases.push({cards,size,interval,sync,limit})
  const exports = pythonExports(cases)
  assert.equal(exports.length,2025)
  for (const [i,config] of cases.entries()) {
    const {size,limit} = config
    const result = pipeline(trace,config)
    assert.equal(traceCsv(result.rows),exports[i],JSON.stringify(config))
    let source=0, version=0, start=0, accepted=0, expired=0, uniform=0
    for (const [j,r] of result.rows.entries()) {
      const active = trace[j].filter(g=>new Set(g.rewards.slice(0,size)).size>1)
      const useful = active.length*size
      const stale = version-source>limit
      assert.deepEqual([r.source,r.version,r.lag,r.start],[source,version,version-source,start])
      assert.equal(r.generated-start,result.batches[j].seconds)
      assert.equal(r.scored-r.generated,2)
      assert.equal(r.uniform+r.expired+r.accepted,trace[j].length*size)
      assert.equal(r.accepted,stale?0:useful)
      assert.equal(r.expired,stale?useful:0)
      assert.equal(r.work,stale?0:sum(active.flatMap(g=>g.seconds.slice(0,size))))
      if (r.accepted) version++
      else assert.equal(r.end,r.train)
      if (r.sync_end!=='') source=version
      start=r.sync_end===''?r.scored:r.sync_end
      accepted+=r.accepted
      uniform+=r.uniform
      expired+=r.expired
    }
    assert.equal(accepted+uniform+expired,18*size)
    assert.deepEqual([result.accepted,result.uniform,result.expired,result.updates],[accepted,uniform,expired,version])
    assert.equal(result.finish,result.rows.at(-1).sync_end)
    close(result.rate,accepted*3600/result.finish)
    close(result.gpuMinutes,8*result.finish/60)
  }
})

test('zero-variance groups never count as expired and the last partial window still synchronizes', () => {
  const flat = {seconds:[1,1],rewards:[1,1]}, mixed = {seconds:[2,3],rewards:[1,0]}
  const opts = {size:2,cards:4,interval:3,sync:4,limit:0}
  const result = pipeline([[flat],[mixed],[flat,mixed],[mixed]],opts)
  assert.deepEqual(result.rows.map(r=>[r.source,r.version,r.uniform,r.expired,r.accepted,r.sync_end]),[
    [0,0,2,0,0,''],[0,0,0,0,2,''],[0,1,2,2,0,17],[1,1,0,0,2,30]
  ])
  const empty = pipeline([[flat]],opts)
  assert.deepEqual([empty.updates,empty.rate,empty.finish],[0,0,7])
})

test('default CLI reports all splits and exports the four-card sampling schedule', () => {
  const defaults = {cards:4,size:4,interval:2,sync:4,limit:1}
  assert.equal(cli('--csv'),traceCsv(pipeline(trace,defaults).rows))
  const lines = splits.map(cards=>{
    const r = pipeline(trace,{...defaults,cards})
    assert.deepEqual([r.updates,r.uniform,r.expired,r.accepted],[6,12,0,60])
    return `${cards}+${8-cards} seconds=${r.finish} updates=6 uniform=12 expired=0 accepted=60 `+
      `per_hour=${r.rate.toFixed(2)} GPU-min=${r.gpuMinutes.toFixed(2)}`
  })
  assert.equal(cli(),lines.join('\n')+'\n')
})

test('bad traces and out-of-range CLI options fail before writing any CSV', t => {
  const dir = mkdtempSync(join(tmpdir(),'ai-infra-rollouts-'))
  t.after(()=>rmSync(dir,{recursive:true,force:true}))
  const file = join(dir,'trace.json')
  const reject = (reason,...args)=>{
    const proc = spawnSync('python3',[...flags,script,'--csv',...args],opts)
    assert.equal(proc.status,2)
    assert.equal(proc.stdout,'')
    assert.match(proc.stderr,reason)
  }
  const group = {seconds:[1,2,3,4],rewards:[0,1,0,1]}
  for (const [input,reason] of [
    [[],/1 to 200/], [[[]],/1 to 64/], [[[{seconds:[1,2]}]],/seconds and rewards/],
    [[[{...group,seconds:[1,2,3]}]],/same length/],
    [[[{...group,seconds:[1,2,3,0]}]],/integers/],
    [[[{...group,rewards:[0,1,0,true]}]],/0 or 1/]
  ]) {
    writeFileSync(file,JSON.stringify(input))
    reject(reason,file)
  }
  for (const [name,value] of [['cards','8'],['size','3'],['interval','0'],['sync','25'],['limit','-1']])
    reject(new RegExp('--'+name),'--'+name,value)
})
