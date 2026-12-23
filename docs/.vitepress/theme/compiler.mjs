// Fixed-width, contiguous tensors. A model of two guard policies, not a PyTorch runtime.
export function replayGuards(dynamic, mixed) {
  const entries = new Map()
  const rows = [2,4,2,8,4,1,1,6].map((batch,i)=>{
    const dtype = mixed && (i===4 || i===5) ? 'FP64' : 'FP32'
    const guard = dynamic && batch>=2 ? 'B ≥ 2' : 'B = '+batch
    const key = dtype+' '+guard
    const hit = entries.has(key)
    if(!hit) entries.set(key,{id:entries.size+1,first:i+1})
    return {call:i+1,batch,dtype,guard,hit,...entries.get(key),count:entries.size}
  })
  return {rows,count:entries.size,hits:rows.length-entries.size}
}

// Count logical, whole-array transfers in a pointwise FP32 forward pass.
export function fusion(elements, splitMul, splitAdd, returnMul) {
  const ops = ['乘 2','加 1','ReLU']
  const names = ['x','u','v','y']
  const rows = []
  let first = 0
  for(const [i,end] of [splitMul,splitAdd,true].entries()){
    if(!end) continue
    const outputs = [names[i+1]]
    if(returnMul && first===0 && i>0) outputs.unshift('u')
    rows.push({input:names[first],ops:ops.slice(first,i+1),outputs})
    first = i+1
  }
  const writes = rows.reduce((n,row)=>n+row.outputs.length,0)
  return {rows,writes,reads:rows.length,bytes:(rows.length+writes)*elements*4}
}

// The lesson's straight-line, side-effect-free i32 subset has one live result.
const input = [
  ['zero','constant'],['a','addi','x','zero'],['b','muli','a','x'],
  ['c','muli','x','x'],['unused','addi','x','x'],['out','addi','b','c']
]
export const rules = {zero:'消除加零',cse:'合并公共子表达式',dce:'删除死代码'}

function applyRule(code, rule) {
  if(rule==='dce') {
    const live = new Set(['out'])
    return code.slice().reverse().filter(([name,op,...args])=>{
      if(!live.has(name)) return false
      args.forEach(arg=>live.add(arg))
      return true
    }).reverse()
  }
  const seen = new Map(), aliases = new Map(), kept = []
  for(const [name,op,...operands] of code) {
    const args = operands.map(k=>aliases.get(k) ?? k)
    const key = [op,...args].join(' ')
    if(rule==='zero' && op==='addi' && args[1]==='zero') aliases.set(name,args[0])
    else if(rule==='cse' && seen.has(key)) aliases.set(name,seen.get(key))
    else {
      seen.set(key,name)
      kept.push([name,op,...args])
    }
  }
  return kept
}

export function rewrite(history,x) {
  const code = history.reduce(applyRule,input)
  const values = {x}
  const lines = code.map(([name,op,a,b])=>{
    const value = op==='constant' ? 0 : op==='addi' ? (values[a]+values[b])|0 : Math.imul(values[a],values[b])
    values[name] = value
    const expr = op==='constant' ? 'constant 0' : op+' %'+a+', %'+b
    return {name,op,value,expr:'%'+name+' = '+expr}
  })
  return {lines,productCount:lines.filter(l=>l.op==='muli').length,output:values.out}
}

// E and W in us (three fractional digits), C in whole us. Compute in integer ns.
export const cpuSample = {eager:280.440,warm:91.746,extra:18884768,calls:100082,again:false}
export function compileCost({eager,warm,extra,calls,again}) {
  const validTime = t=>Number.isFinite(t) && t>=0.001 && t<=100000 && Number(t.toFixed(3))===t
  if(!validTime(eager) || !validTime(warm) || !Number.isInteger(extra) || extra<0 || extra>1e9 ||
     !Number.isInteger(calls) || calls<1 || calls>1e7) return null
  const e=Math.round(eager*1000), w=Math.round(warm*1000), c=extra*1000
  const delta=e-w
  const once=delta>0 ? Math.floor(c/delta)+1 : null
  const twice=delta>0 ? Math.floor(2*c/delta)+1 : null
  const first=again && once>=121 ? twice : once
  // When the second cost does not erase the first lead, that lead is uninterrupted.
  const lasting=again && twice>121 ? twice : first
  const at=n=>{
    const charges=again && n>=121 ? 2 : 1
    return {n,charges,eager:n*e,compiled:n*w+charges*c,saving:n*delta-charges*c}
  }
  const marks=[1,calls,first,first-1,lasting,lasting-1,...(again?[120,121]:[])]
  const rows=[...new Set(marks.filter(n=>n>0 && n<=calls))].sort((a,b)=>a-b).map(at)
  return {first,lasting,rows,current:at(calls)}
}

export function costCsv(rows) {
  const values=rows.map(r=>[r.n,r.charges,r.eager,r.compiled,r.saving].join(','))
  return ['calls,charges,eager_ns,compiled_ns,saved_ns',...values,''].join('\n')
}
