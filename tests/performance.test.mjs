import test from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { execFileSync } from 'node:child_process'
import { transpose, grouped, trace, overlap, bucketCsv } from '../docs/.vitepress/theme/performance.mjs'

test('padding removes bank conflicts without changing the transposed global writes', () => {
  for (const last of [false,true]) {
    const naive = transpose(0,last)
    assert.deepEqual([naive.count,naive.sectors,naive.useful,naive.conflict],[32,32,1/8,0])
    assert.equal(naive.lanes[31].word,31000+(last?992:0))
    const count = last ? 8 : 32
    for (const pitch of [32,33]) {
      const warp = transpose(pitch,last)
      assert.deepEqual([warp.count,warp.sectors,warp.useful],[count,count/8,1])
      assert.equal(warp.conflict,pitch===32?count:1)
      assert.equal(warp.banks.reduce((x,y)=>x+y,0),count)
      for (const l of warp.lanes) {
        assert.equal(l.active,l.lane<count)
        if (!l.active) continue
        assert.equal(l.word,(last?992:0)+l.lane)
        assert.equal(l.sector,Math.floor(l.word/8))
        assert.equal(l.bank,pitch===32?0:l.lane)
      }
    }
  }
})

test('grouped order covers every tile once, including the final short group', () => {
  assert.equal(grouped(1).blocks,5)
  assert.equal(grouped(2).blocks,4)
  assert.deepEqual(grouped(2,16).rows,[4])
  for (let group=1; group<=5; group++) {
    const order = []
    for (let first=0; first<5; first+=group)
      for (let col=0; col<4; col++)
        for (let row=first; row<Math.min(first+group,5); row++) order.push([row,col])
    for (const size of [1,2,4,8]) for (let start=0; start<=20-size; start++) {
      const {selected,grid,blocks} = grouped(group,start,size)
      const window = order.slice(start,start+size)
      assert.deepEqual(selected.map(t=>[t.row,t.col]),window)
      assert.equal(blocks,new Set(window.map(t=>t[0])).size+new Set(window.map(t=>t[1])).size)
      assert.deepEqual(grid.filter(t=>t.active).map(t=>t.pid).sort((a,b)=>a-b),selected.map(t=>t.pid))
      grid.forEach((t,i)=>assert.equal(t.row*4+t.col,i))
    }
  }
})

test('the join waits for both branches, so kernel savings may be partly or fully hidden', () => {
  assert.deepEqual(trace().map(p=>[p.step,p.wait,p.saved]),[[300,0,0],[260,40,40],[260,80,40]])
  assert.deepEqual(trace(0,0).map(p=>p.step),[260,180,140])
  assert.deepEqual(trace(80,240).map(p=>p.saved),[0,0,0])
  assert.deepEqual(trace(300,400).map(p=>p.step),[480,420,420])
  assert.equal(trace(120,100)[2].saved,120)
})

test('serial reductions match the closed form across all bucket sizes, latencies and rank delays', () => {
  for (const k of [1,2,3,6]) for (let a=0; a<=2000; a+=100) for (let lag=0; lag<=3000; lag+=100) {
    const run = overlap(k,a,lag)
    const interval = 1000*k, duration = 600*k+a, count = 6/k
    const end = lag+interval+duration+(count-1)*Math.max(interval,duration)
    assert.equal(run.rows.length,count)
    assert.equal(run.backward,6000+lag)
    assert.equal(run.communication,count*duration)
    assert.equal(run.step,end)
    assert.equal(run.tail,end-run.backward)
  }
})

test('bucket exports agree with the Python replay and lesson 68 CSV', () => {
  const article = readFileSync(new URL('../docs/articles/overlap-replay.md',import.meta.url),'utf8')
  for (const [k,a,lag] of [[1,800,0],[2,800,1000],[3,0,0],[6,2000,3000]]) {
    const csv = execFileSync('python3',['-I','examples/performance/overlap.py',
      '--bucket',String(k),'--latency',String(a),'--lag',String(lag),'--csv'],{encoding:'utf8'})
    assert.equal(bucketCsv(overlap(k,a,lag).rows),csv)
    if (k===2) assert.ok(article.replaceAll('\r\n','\n').includes('```text\n'+csv+'```'))
  }
})

test('the CUDA source matches the two-pass reduction in lesson 61', () => {
  const article = readFileSync(new URL('../docs/articles/block-reduce.md',import.meta.url),'utf8')
  const source = readFileSync(new URL('../examples/gpu/block_reduce.cu',import.meta.url),'utf8')
  assert.equal(article.split('```cpp')[1].split('```')[0].trim(),source.trim())
})
