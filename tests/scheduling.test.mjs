import test from 'node:test'
import assert from 'node:assert/strict'
import { execFileSync, spawnSync } from 'node:child_process'
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { backfill, locality, groupPlacement, replay, queueCsv } from '../docs/.vitepress/theme/scheduling.mjs'

const root = new URL('../',import.meta.url)
const jobs = JSON.parse(readFileSync(new URL('docs/.vitepress/theme/jobs.json',root),'utf8'))
const script = 'examples/scheduling/replay.py'
const opts = {cwd:root,encoding:'utf8'}
const cli = (...args) => execFileSync('python3',['-I','-S',script,...args],opts)
const sum = values => values.reduce((a,b)=>a+b,0)

test('backfill finds the first continuous interval preserving all eight GPUs for H', () => {
  for (let cards=1;cards<=4;cards++) for (let limit=1;limit<=16;limit++) {
    const used = [...Array(10).fill(6),...Array(12).fill(8),...Array(limit).fill(0)]
    const start = used.findIndex((_,t)=>used.slice(t,t+limit).every(n=>n+cards<=8))
    const end = start+limit
    for (let t=start;t<end;t++) used[t]+=cards
    assert.deepEqual(used.slice(10,22),Array(12).fill(8))
    assert.deepEqual(backfill(cards,limit),{
      fits:cards<=2,inTime:limit<=10,early:start===0,start,end,
      finish:used.findLastIndex(n=>n>0)+1,reserved:10,idle:80-sum(used.slice(0,10))
    })
  }
})

test('all 2048 GPU locality requests match exhaustive submask and pair counts, including ties', () => {
  const devices = Array.from({length:8},(_,i)=>i)
  const lex = (a,b)=>a.ids.join('').localeCompare(b.ids.join(''))
  for (let mask=0;mask<256;mask++) for (let count=1;count<=4;count++) for (const nic of ['A','B']) {
    const choices = []
    for (let subset=mask;subset;subset=(subset-1)&mask) {
      const ids = devices.filter(i=>subset&(1<<i))
      if (ids.length!==count) continue
      const domain = i=>i<4?'A':'B'
      const remote = ids.filter(i=>domain(i)!==nic).length
      let pairs = 0
      for (const i of ids) for (const j of ids) if (i<j && domain(i)!==domain(j)) pairs++
      choices.push({ids,remote,pairs})
    }
    const first = choices.sort(lex)[0]
    choices.sort((a,b)=>a.remote-b.remote || a.pairs-b.pairs || lex(a,b))
    assert.deepEqual(locality(mask,count,nic),{first,best:choices[0],choices})
  }
})

test('all 126 group placements distinguish productive, held and idle GPUs', () => {
  const workers = (team,n)=>Array.from({length:n},(_,i)=>team+(i+1))
  for (let capacity=2;capacity<=8;capacity++) for (const a of [2,3,4]) {
    for (const b of [2,3,4]) for (const atomic of [false,true]) {
      const A = workers('A',a), B = workers('B',b)
      const left = a<=capacity ? capacity-a : capacity
      const slots = atomic ? [...(a<=capacity?A:[]),...(b<=left?B:[])]
        : [...A,...B].sort((x,y)=>Number(x[1])-Number(y[1])).slice(0,capacity)
      const ready = ['A','B'].filter(team=>slots.includes(team+(team==='A'?a:b)))
      const have = {A:sum(A.map(id=>Number(slots.includes(id)))),B:sum(B.map(id=>Number(slots.includes(id))))}
      const held = slots.length-sum(ready.map(team=>have[team]))
      if (atomic) assert.equal(held,0)
      assert.deepEqual(groupPlacement(capacity,a,b,atomic),{slots,have,ready,idle:capacity-slots.length,held})
    }
  }
})

// Run the actual argparse and CSV paths for the full grid with one interpreter startup.
function pythonExports(cases) {
  const program = `
import contextlib, io, json, runpy, sys
script = sys.argv[1]
main = runpy.run_path(script)["main"]
exports = []
for policy, quota, delay in json.load(sys.stdin):
    sys.argv = [script, "--policy", policy, "--quota-a", str(quota), "--delay-b", str(delay), "--csv"]
    with contextlib.redirect_stdout(io.StringIO()) as output:
        main()
    exports.append(output.getvalue())
print(json.dumps(exports))
`
  return JSON.parse(execFileSync('python3',['-I','-S','-c',program,script],{...opts,input:JSON.stringify(cases)}))
}

test('135 queue replays match the Python CSV byte for byte and conserve every GPU-minute', () => {
  const cases = []
  for (const policy of ['fixed','shared','borrow']) for (let quota=2;quota<=6;quota++)
    for (let delay=0;delay<=8;delay++) cases.push([policy,quota,delay])
  const exports = pythonExports(cases)
  assert.equal(exports.length,135)
  const original = structuredClone(jobs)
  for (const [index,[policy,quota,delay]] of cases.entries()) {
    const p = replay(jobs,policy,quota,delay)
    assert.equal(queueCsv(p.rows),exports[index],cases[index].join('/'))
    assert.deepEqual(p.rows.map(r=>r.id).sort(),jobs.map(j=>j.id).sort())
    for (const r of p.rows) {
      const job = jobs.find(j=>j.id===r.id)
      assert.equal(r.team,r.id[0])
      assert.equal(r.arrival,job.arrival+(r.team==='B'?delay:0))
      assert.ok(r.wait>=0 && r.start===r.arrival+r.wait)
      assert.equal(r.end,r.start+job.duration)
      assert.equal(r.gpus,job.gpus)
    }
    assert.equal(p.finish,Math.max(...p.rows.map(r=>r.end)))
    assert.equal(p.frames.length,p.finish)
    for (const [t,frame] of p.frames.entries()) {
      const used = team=>sum(p.rows.filter(r=>r.team===team && r.start<=t && t<r.end).map(r=>r.gpus))
      const queue = p.rows.filter(r=>r.arrival<=t && t<r.start).map(r=>r.id)
      assert.deepEqual(frame,{t,A:used('A'),B:used('B'),queue})
      assert.ok(frame.A+frame.B<=8)
      if (policy==='fixed') assert.ok(frame.A<=quota && frame.B<=8-quota)
    }
    assert.equal(p.allocated,138)
    assert.equal(sum(p.frames.map(f=>f.A+f.B)),p.allocated)
    assert.equal(p.occupancy,100*p.allocated/(8*p.finish))
    for (const team of ['A','B']) {
      const rows = p.rows.filter(r=>r.team===team)
      const waits = rows.map(r=>r.wait)
      assert.deepEqual(p[team],{mean:sum(waits)/rows.length,max:Math.max(...waits)})
      assert.ok(rows.every((r,i)=>!i || r.start>=rows[i-1].start))
    }
  }
  assert.deepEqual(jobs,original)
})

test('default reports preserve the tradeoff between team waits at equal occupancy', () => {
  assert.equal(jobs.length,13)
  const lines = []
  for (const [policy,finish,a,maxA,b,maxB] of [
    ['fixed',29,11,18,0.8,3],['shared',21,3.5,8,7.4,9],['borrow',21,4.375,9,5.4,7]
  ]) {
    const p = replay(jobs,policy,4,0)
    assert.deepEqual([p.finish,p.A.mean,p.A.max,p.B.mean,p.B.max],[finish,a,maxA,b,maxB])
    lines.push(policy+': finish='+finish+' min, allocated=138 GPU-min, occupancy='+p.occupancy.toFixed(2)+'%')
    for (const team of ['A','B'])
      lines.push('  '+team+': mean_wait='+p[team].mean.toFixed(2)+' min, max_wait='+p[team].max+' min')
  }
  assert.equal(cli(),lines.join('\n')+'\n')
  assert.equal(cli('--csv'),queueCsv(replay(jobs,'borrow',4,0).rows))
})

test('replay CLI rejects malformed workloads and out-of-range settings before CSV export', t => {
  const dir = mkdtempSync(join(tmpdir(),'ai-infra-scheduling-'))
  t.after(()=>rmSync(dir,{recursive:true,force:true}))
  const file = join(dir,'jobs.json')
  const rejected = (reason,...args)=>{
    const proc = spawnSync('python3',['-I','-S',script,'--csv',...args],opts)
    assert.equal(proc.status,2)
    assert.equal(proc.stdout,'')
    assert.match(proc.stderr,reason)
  }
  const job = jobs[0]
  for (const [input,reason] of [
    [[],/1 to 200/], [Array(201).fill(job),/1 to 200/],
    [[job,job],/unique job id/], [[{...job,id:'C1'}],/unique job id/],
    [[{...job,extra:1}],/arrival, gpus and duration/],
    [[{...job,arrival:-1}],/A1\.arrival/], [[{...job,duration:0}],/A1\.duration/],
    [[{...job,gpus:3}],/A1\.gpus/], [[{...job,gpus:true}],/A1\.gpus/]
  ]) {
    writeFileSync(file,JSON.stringify(input))
    rejected(reason,file)
  }
  rejected(/--policy/,'--policy','unknown')
  rejected(/--quota-a/,'--quota-a','1')
  rejected(/--delay-b/,'--delay-b','9')
})
