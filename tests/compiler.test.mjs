import test from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { replayGuards, fusion, rewrite, compileCost, costCsv, cpuSample } from '../docs/.vitepress/theme/compiler.mjs'

test('guard hits match the observed backend counts and version reuse',()=>{
  const runs=[
    [false,false,[1,2,2,3,3,4,4,5]],
    [true,false, [1,1,1,1,1,2,2,2]],
    [false,true, [1,2,2,3,4,5,6,7]],
    [true,true,  [1,1,1,1,2,3,4,4]]
  ]
  for(const [dynamic,mixed,expected] of runs){
    const {rows,count,hits}=replayGuards(dynamic,mixed)
    assert.deepEqual(rows.map(r=>r.count),expected)
    assert.equal(hits+count,8)
    for(const row of rows){
      const original=rows[row.first-1]
      assert.ok(row.first<=row.call)
      assert.equal(row.hit,row.call!==row.first)
      assert.equal(original.id,row.id)
      assert.equal(original.dtype,row.dtype)
      if(!dynamic||row.batch===1) assert.equal(original.batch,row.batch)
      else assert.ok(original.batch>=2)
    }
  }
})

test('each FP32 cut writes and reloads one array, returning u never writes it twice',()=>{
  for(const n of [65536,262144,1048576,4194304]){
    for(const a of [false,true]) for(const b of [false,true]) for(const extra of [false,true]){
      const flow=fusion(n,a,b,extra)
      assert.equal(flow.bytes,4*n*(2+2*a+2*b+Number(extra&&!a)))
      assert.deepEqual(flow.rows.flatMap(r=>r.ops),['乘 2','加 1','ReLU'])
      const writes=flow.rows.flatMap(r=>r.outputs)
      assert.equal(writes.filter(k=>k==='u').length,Number(extra||a))
      assert.equal(writes.at(-1),'y')
      assert.deepEqual(flow.rows.map(r=>r.input),['x',...(a?['u']:[]),...(b?['v']:[])])
    }
  }
})

test('pass order changes multiplication count but preserves signed i32 bit patterns',()=>{
  assert.equal(rewrite(['zero','cse','dce'],-7).productCount,1)
  assert.equal(rewrite(['cse','zero','dce'],-7).productCount,2)
  let paths=[[]]
  for(let i=0;i<=4;i++){
    for(const path of paths) for(const x of [0,1,-7,32768,46341,65536,2147483647,-2147483648]){
      const {lines,output}=rewrite(path,x)
      const names=new Set(['x'])
      for(const {name,expr} of lines) {
        const operands=expr.split(' = ')[1].matchAll(/%(\w+)/g)
        for(const [,k] of operands) assert.ok(names.has(k))
        assert.ok(!names.has(name))
        names.add(name)
      }
      assert.equal(output,Number(BigInt.asIntN(32,2n*BigInt(x)**2n)))
    }
    paths=paths.flatMap(p=>['zero','cse','dce'].map(r=>[...p,r]))
  }
})

test('first and lasting leads agree with direct replay, including exact ties at a recompile',()=>{
  for(const again of [false,true]) for(const extra of [0,60,61,100,120,121,200]){
    for(const warm of [39,40,41,42]){
      const b=compileCost({eager:41,warm,extra,calls:500,again})
      let elapsed=0,first=null,lasting=null
      for(let n=1;n<=500;n++){
        if(n===1 || (again&&n===121)) elapsed+=extra
        elapsed+=warm
        const lead=41*n>elapsed
        if(lead && !first) first=n
        if(!lead) lasting=null
        else if(!lasting) lasting=n
      }
      assert.deepEqual([b.first,b.lasting,b.current.compiled],[first,lasting,elapsed*1000])
      assert.equal(b.rows.at(-1).n,500)
    }
  }
  for(const bad of [{extra:-1},{eager:''},{calls:0},{calls:1.5},{warm:0.0001}]){
    assert.equal(compileCost({...cpuSample,...bad}),null)
  }
})

test('CPU preset and exported crossover match the 20 recorded round means',()=>{
  const read=name=>readFileSync(new URL('../examples/compiler/'+name,import.meta.url),'utf8')
  const rows=read('cpu-rounds.csv').trim().split('\n').slice(1).map(line=>line.split(','))
  assert.equal(rows.length,20)
  const median=i=>{
    const values=rows.map(r=>Number(r[i])).sort((a,b)=>a-b)
    return Math.round((values[9]+values[10])/2)
  }
  const run=read('cpu-run.txt')
  const [,wrap,first]=run.match(/wrap_ms=([\d.]+) first_ms=([\d.]+)/)
  assert.equal(median(2),cpuSample.eager*1000)
  assert.equal(median(3),cpuSample.warm*1000)
  assert.equal(Math.round((Number(wrap)+Number(first))*1000-median(3)/1000),cpuSample.extra)
  const budget=compileCost(cpuSample)
  assert.equal(budget.first,100082)
  assert.match(costCsv(budget.rows),/100081,1,28066715640,28066799426,-83786\n100082,1,28066996080,28066891172,104908\n$/)
})
