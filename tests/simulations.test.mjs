import {test} from 'node:test'
import assert from 'node:assert/strict'
import {simulations as sim} from '../docs/.vitepress/theme/simulations.mjs'
const row=(s,i)=>s.grids[i].cells.map(c=>c.value)
const stat=(s,i)=>s.stats[i][1]
for (const [id,model] of Object.entries(sim)) {
  test(id+' · validate every parameter combination',()=>{
    for(const a of model.fields[0].options) for(const b of model.fields[1].options){
      const steps=model.run(a,b)
      const end=steps.at(-1)
      assert.ok(steps.length>1)
      assert.doesNotMatch(JSON.stringify(steps),/null|NaN|undefined/)
      if(id==='warps'){
        assert.ok(end.grids.every(g=>g.cells.every(c=>c.value==='完成')))
        assert.equal(steps.length-stat(end,2),8*a/32)
        assert.ok(steps.every(s=>parseInt(stat(s,1))<=b))
      } else if(id==='access'){
        const addresses=Array.from({length:32},(_,i)=>i*a+b)
        assert.equal(stat(end,0),new Set(addresses.map(j=>Math.floor(j/8))).size)
        assert.equal(stat(end,2),(a===33?1:a)+' 路')
      } else if(id==='tiles'){
        assert.equal(stat(end,1),64)
        assert.deepEqual(row(end,2), Array(4).fill([30,40,50,60]).flat())
      } else if(id==='flash'){
        const exps=[1,2,0,4,3,-1,5,2].slice(0,b).map(Math.exp)
        const ref=exps.reduce((s,v,i)=>s+v*[2,4,6,8,3,7,1,5][i],0)/exps.reduce((x,y)=>x+y)
        assert.ok(Math.abs(stat(end,2)-ref)<0.000051)
      } else if(id==='pages'){
        assert.equal(stat(steps[3],2),b==='开启'?1:0)
        assert.deepEqual(row(steps[3],2),row(steps[4],2))
        assert.equal(stat(steps[4],1),a+1)
        assert.equal(stat(end,0),6)
        assert.equal(stat(end,1),0)
      } else if(id==='ring'){
        assert.equal(steps.length,2*a-1)
        for(let r=0;r<a;r++)for(let c=0;c<a;c++){
          assert.equal(row(end,r)[c],b==='求和'?a*(c+1)+5*a*(a-1):10*(a-1)+c+1)
        }
      }
    }
  })
}
