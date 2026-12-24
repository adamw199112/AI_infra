import test from 'node:test'
import assert from 'node:assert/strict'
import { execFileSync, spawnSync } from 'node:child_process'
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import {
  manifest, changes, parseAnswer, passAtK, sampling, judging, resample, wilson, release, reportCsv
} from '../docs/.vitepress/theme/evaluation.mjs'

const root = new URL('../',import.meta.url)
const data = JSON.parse(readFileSync(new URL('docs/.vitepress/theme/evaluation.json',root),'utf8'))
const script = 'examples/evaluation/regression.py'
const opts = {cwd:root,encoding:'utf8'}
const flags = ['-I','-B','-S']
const sum = values=>values.reduce((a,b)=>a+b,0)
const close = (actual,expected)=>assert.ok(Math.abs(actual-expected)<1e-9,actual+' vs '+expected)

test('manifest pairs only unique valid inputs and separates rescoring from generation', () => {
  const bad = {broken:{Q2:'缺失',Q4:'重复',Q5:'缺失',Q6:'额外'},complete:{},
    changed:{Q3:'输入变化'},invalid:{Q5:'输出损坏'}}
  const ids = ['Q1','Q2','Q3','Q4','Q5']
  assert.equal(Object.keys(changes).length,7)
  for (const [scenario,issues] of Object.entries(bad)) for (const change of Object.keys(changes)) {
    const m = manifest(scenario,change)
    const valid = ids.filter(id=>!issues[id])
    assert.deepEqual(m.received,scenario==='broken'?['Q1','Q3','Q4','Q4','Q6']:ids)
    assert.equal(m.matched,valid.length)
    const reusable = ['none','score'].includes(change) ? valid : []
    assert.equal(m.reused,reusable.length)
    assert.deepEqual(m.rerun,ids.filter(id=>!reusable.includes(id)))
    assert.deepEqual(m.rows.map(r=>r.id),scenario==='broken'?[...ids,'Q6']:ids)
    for (const {id,count,status,action} of m.rows) {
      assert.equal(count,m.received.filter(x=>x===id).length)
      assert.equal(status,issues[id]??'可对齐')
      assert.equal(action,id==='Q6'?'隔离':!reusable.includes(id)?'重新生成':change==='score'?'重新评分':'复用得分')
    }
  }
})

test('three scoring rules distinguish wrong answers, malformed text and timeouts', () => {
  assert.equal(parseAnswer(' a ','strict'),' a ')
  assert.equal(parseAnswer(' a ','normal'),'A')
  assert.equal(parseAnswer(' {"answer":"d"} ','structured'),'D')
  for (const raw of ['null','A or B','E','{"answer":3}','{"answer":"A","why":1}','["B"]','{'])
    assert.equal(parseAnswer(raw,'structured'),null)
  for (const [rule,hits,wrong,invalid,first] of [
    ['strict',[1,1,0],9,0,1],['normal',[2,1,2],6,0,2],['structured',[3,2,2],3,1,2]
  ]) for (let k=1;k<=4;k++) {
    const s = sampling(rule,k)
    assert.deepEqual(s.rows.map(r=>r.hits),hits)
    assert.deepEqual(s.counts,{'正确':sum(hits),'错误':wrong,'解析失败':invalid,'超时':1})
    assert.equal(s.rows[1].items[3].status,'超时')
    close(s.first,first/3)
    close(s.score,sum(hits.map(c=>passAtK(4,c,k)))/3)
    assert.equal(s.expectedTokens,27*k/4)
    assert.equal(s.prefixTokens,[3,8,21,27][k-1])
    if (rule==='structured') assert.deepEqual(s.rows.map(r=>r.vote),['A','B','C'])
  }
  close(sampling('normal',2).score,13/18)
})

test('pass@k matches all subsets of up to eight attempts and rejects invalid counts', () => {
  for (let n=1;n<=8;n++) for (let k=1;k<=n;k++) {
    const subsets = Array.from({length:2**n},(_,mask)=>mask)
      .filter(mask=>mask.toString(2).replaceAll('0','').length===k)
    for (let c=0;c<=n;c++) {
      const success = subsets.filter(mask=>mask&(2**c-1))
      close(passAtK(n,c,k),success.length/subsets.length)
    }
  }
  for (const args of [[0,0,1],[4,-1,2],[4,5,1],[4,1,0],[4,1,5],[4,1.5,2],[4,1,NaN]])
    assert.throws(()=>passAtK(...args),RangeError)
})

test('blind order reversal preserves identities and exposes wins hidden by totals', () => {
  const normal = judging(false), reverse = judging(true)
  assert.deepEqual(normal.rows.map(r=>r.kind),['稳定','稳定','稳定','翻转','翻转','双平','胜平变化','无效'])
  for (const [run,wins,ties,invalid] of [[normal,[2,3,5,7],1,1],[reverse,[2,3,4,8],2,0]]) {
    assert.deepEqual([run.A,run.B,run.ties,run.invalid],[2,4,ties,invalid])
    assert.deepEqual(run.rows.filter(r=>r.pick==='B').map(r=>r.id),wins.map(n=>'Q'+n))
  }
})

test('paired draws reproduce the lesson for both individual questions and blocks of five', () => {
  for (const [seed,question,block] of [[42,5,5],[7,2,0],[2026,5,7]]) for (const grouped of [false,true]) {
    const {first,low,high,bins} = resample(grouped,seed)
    assert.deepEqual([first,low,high],grouped?[block,-15,20]:[question,-7,11])
    assert.equal(bins.length,41)
    assert.equal(sum(bins),2000)
    assert.deepEqual(resample(grouped,seed).bins,bins)
  }
})

test('Wilson endpoints solve the score equation even at zero and perfect accuracy', () => {
  for (let n=1;n<=40;n++) for (let hits=0;hits<=n;hits++) {
    const [lo,hi] = wilson(hits,n).map(x=>x/100)
    assert.ok(0<=lo && lo<hi && hi<=1)
    // Subtracting the radius can leave a tiny positive residual at zero hits.
    assert.ok(lo<=hits/n+1e-14 && hi>=hits/n-1e-14,JSON.stringify({hits,n,lo,hi}))
    for (const p of [lo,hi]) close((hits-n*p)**2,1.96**2*n*p*(1-p))
  }
})

const defaults = {weight:40,min:25,drop:5,latency:900,cost:25}
const relaxed = {weight:40,min:20,drop:15,latency:1040,cost:21}
test('release checks include equality, distinguish missing evidence and prioritize failures', () => {
  const r = release(data,defaults)
  assert.deepEqual(r.parts.map(p=>[p.n,p.base,p.candidate,p.regressions]),[
    [40,26,34,['F08','F35']],[20,16,13,['K03','K07','K14','K19']]
  ])
  assert.deepEqual([r.base,r.candidate,r.diff,r.p95,r.price],[71,77,6,1040,21])
  assert.deepEqual(r.checks.map(c=>c.status),['通过','通过','证据不足','未通过','通过'])
  assert.equal(r.status,'未通过')
  assert.equal(release(data,relaxed).status,'通过')
  assert.equal(release(data,{...relaxed,min:25}).status,'证据不足')
  for (const change of [{drop:10},{latency:1020},{cost:20},{weight:60,latency:1200,cost:30}])
    assert.equal(release(data,{...relaxed,...change}).status,'未通过')
})

test('integer traffic copies give the same weighted P95, including exact threshold crossings', () => {
  for (let weight=10;weight<=90;weight+=5) {
    const rows = [...data].reverse()
    const result = release(rows,{...defaults,weight})
    // At equal group weights, each of 20 key items carries twice the traffic of one of 40 FAQ items.
    const times = rows.flatMap(r=>Array(r.group==='key'?weight*2:100-weight).fill(r.ms)).sort((a,b)=>a-b)
    assert.equal(times.length,4000)
    assert.equal(result.p95,times[3799])
    close(result.price,15+weight*0.15)
    close(result.diff,20-weight*0.35)
  }
  assert.equal(release(data,{...defaults,weight:20}).p95,980)
})

test('Python and browser export identical summary and detail CSV across 17 traffic weights', () => {
  const cases = []
  for (let weight=10;weight<=90;weight+=5)
    for (const params of [defaults,relaxed,{min:40,drop:20,latency:1200,cost:30}])
      for (const csv of ['detail','summary']) cases.push({...params,weight,csv})
  const code = `
import contextlib, io, json, runpy, sys
script = sys.argv[1]
main = runpy.run_path(script)["main"]
for args in json.load(sys.stdin):
    args["minimum"] = args.pop("min")
    sys.argv = [script] + [f"--{k}={v}" for k, v in args.items()]
    with contextlib.redirect_stdout(io.StringIO()) as out:
        main()
    print(json.dumps(out.getvalue()))
`
  const lines = execFileSync('python3',[...flags,'-c',code,script],{...opts,input:JSON.stringify(cases)})
    .trimEnd().split('\n')
  assert.equal(lines.length,cases.length)
  for (const [i,params] of cases.entries())
    assert.equal(reportCsv(release(data,params),params,params.csv==='detail'),JSON.parse(lines[i]),JSON.stringify(params))
})

test('invalid IDs, missing groups, bad values and CLI settings cannot produce a partial report', t=>{
  const dir = mkdtempSync(join(tmpdir(),'ai-infra-eval-'))
  t.after(()=>rmSync(dir,{recursive:true,force:true}))
  const file = join(dir,'invalid.json')
  const reject = (reason,...args)=>{
    const p = spawnSync('python3',[...flags,script,'--csv','summary',...args],opts)
    assert.equal(p.status,2)
    assert.equal(p.stdout,'')
    assert.match(p.stderr,reason)
  }
  const a = data[0], b = data.at(-1)
  for (const [rows,reason] of [
    [[a],/paired results/],[[a,a],/unique/],[[a,data[1]],/both faq and key/],
    [[a,{...b,base:2}],/\.base/],[[a,{...b,candidate:true}],/\.candidate/],
    [[a,{...b,ms:0}],/\.ms/],[[a,{...b,milli_yuan:-1}],/\.milli_yuan/]
  ]) {
    writeFileSync(file,JSON.stringify(rows))
    reject(reason,file)
  }
  reject(/--weight/,'--weight','12')
  reject(/--minimum/,'--minimum','0')
})
