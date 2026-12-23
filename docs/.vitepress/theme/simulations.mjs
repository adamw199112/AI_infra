// Each step is a snapshot. Seeking backwards never changes the simulated state.
const seq = (n, f = i=>i) => Array.from({length:n}, (_,i)=>f(i))
const cell = (value, active=false, tip='') => ({value, active, tip})
const grid = (title, cols, cells) => ({title, cols, cells})
const field = (name, options) => ({name, options})
const fmt = n => +n.toFixed(4)
const frame = (title, note, stats, grids) => ({title, note, stats, grids})

function warps(threads, slots) {
  // One SM, one issuing warp per tick. A load takes four ticks to become ready.
  const k = threads/32, capacity = Math.floor(slots/k)
  const state = seq(4,()=>seq(k,()=>({ready:0, phase:0})))
  const resident = new Set(), frames = []
  let next=0, tick=0, idle=0, cursor=0
  while(next<4 || resident.size){
    while(next<4 && resident.size<capacity) resident.add(next++)
    let chosen=-1
    for(let i=0;i<4*k;i++){
      const id=(cursor+i)%(4*k), b=Math.floor(id/k), w=state[b][id%k]
      if(resident.has(b) && w.phase<2 && w.ready<=tick){ chosen=id; break }
    }
    const block=Math.floor(chosen/k), lane=chosen%k
    const w=state[block]?.[lane]
    if(!w) idle++
    else { w.phase++; w.ready=tick+4; cursor=(chosen+1)%(4*k) }
    const label=w ? 'B'+block+' · W'+lane+(w.phase===1?' 发出读请求':' 执行加法') : '等待数据'
    frames.push(frame('时隙 '+tick+' · '+label, '每个 Warp 先读，再等到第 4 个后续时隙才能做加法。一个块全部完成后，下一个时隙才能接纳新块。',
      [['驻留块',resident.size+' / '+capacity],['驻留 Warp',resident.size*k+' / '+slots],['累计空闲', idle]],
      state.map((row,b)=>grid('B'+b+' · '+(resident.has(b)?'驻留':b<next?'退出':'排队'),k,
        row.map(({phase,ready},i)=>cell(phase===2?'完成':!resident.has(b)?'—':phase===0?'可读':ready<=tick?'就绪':'等 '+(ready-tick), b===block&&i===lane,'Warp '+i))))))
    for(const b of resident) if(state[b].every(w=>w.phase===2)) resident.delete(b)
    tick++
  }
  return frames
}

function access(stride, offset){
  const address=seq(32,i=>i*stride+offset)
  return seq(8,i=>{
    const n=(i+1)*4
    const words=address.slice(0,n)
    const counts=f=>words.reduce((map,v)=>map.set(f(v),1+(map.get(f(v))||0)),new Map())
    const sectors=counts(v=>Math.floor(v/8)), banks=counts(v=>v%32)
    return frame('已展开 '+n+' / 32 个线程地址','每格对应一个线程或一个 Bank。上两行分别模拟全局内存与共享内存的独立访问，同样使用 4 字节元素。每步多看 4 个线程，整个 Warp 仍是一条访问指令。',
      [['32 B 扇区',sectors.size],['有效字节占比',fmt(n/8/sectors.size*100)+'%'],['最大冲突度',Math.max(...banks.values())+' 路']],
      [grid('每个线程命中的扇区编号',8,address.map((v,j)=>cell(j<n?Math.floor(v/8):'·',j<n && j>=n-4,'线程 '+j+' 读第 '+v+' 个字'))),
       grid('Bank 0–31 · 各自收到的不同字数',8,seq(32,b=>cell(banks.get(b)||'·',banks.get(b)>1,'Bank '+b))),
       grid('每个线程的字下标',8,address.map((v,j)=>cell(j<n?v:'·',j<n && j>=n-4)))])
  })
}

function tiles(size, depth) {
  const a=seq(16,i=>1+(i%4)), b=seq(16,i=>1+Math.floor(i/4)+(i%4))
  const out=seq(16,()=>0), steps=[]
  function matrix(label,values,hot){
    return grid(label,4,values.map((v,i)=>cell(v,hot(Math.floor(i/4),i%4))))
  }
  steps.push(frame('先读输入','A 的行与 B 的列配对。找出左上角将要计算的输出块，再沿 K 轴分次累加。',
    [['K 下标','—'],['累计乘加',0],['已写回块',0]],
    [matrix('A · 输入',a,()=>false),matrix('B · 权重',b,()=>false),matrix('C · 累加器',out,()=>false)]))
  for(let r=0;r<4;r+=size) for(let c=0;c<4;c+=size) for(let k=0;k<4;k+=depth){
    const inside=(v,lo,n)=>lo<=v && v<lo+n
    for(let i=r;i<r+size;i++) for(let j=c;j<c+size;j++)
      for(let l=k;l<k+depth;l++) out[i*4+j]+=a[i*4+l]*b[l*4+j]
    steps.push(frame('更新 C 的第 '+(r/size*4/size+c/size+1)+' 块','高亮的 A 和 B 子块相乘，结果累加到 C 的高亮位置。K 轴遍历完才写回这一块，灰色的零表示尚未计算。',
      [['K 下标',k+' … '+(k+depth-1)],['累计乘加',steps.length*size*size*depth],['已写回块',Math.floor(steps.length*depth/4)]],
      [matrix('A · 输入',a,(i,j)=>inside(i,r,size)&&inside(j,k,depth)),
       matrix('B · 权重',b,(i,j)=>inside(i,k,depth)&&inside(j,c,size)),
       matrix('C · 累加器',out,(i,j)=>inside(i,r,size)&&inside(j,c,size))]))
  }
  return steps
}

function flash(size, length){
  const scores=[1,2,0,4,3,-1,5,2], values=[2,4,6,8,3,7,1,5]
  let m=-Infinity, l=0, u=0
  const first=frame('从空行开始','初始最大值是负无穷。第一块有有效列时，旧状态的缩放系数为零。未看到有效列之前，归一化输出没有定义。',
    [['分母 ℓ',0],['分子 u',0],['输出 u / ℓ','—']],
    [grid('一行缩放后的分数',8,scores.map((v,j)=>cell(j<length?v:'×'))),grid('对应的标量 V',8,values.map((v,j)=>cell(j<length?v:'×'))),grid('已处理位置的权重 · 当前归一化结果',8,seq(8,()=>cell('·')))])
  return [first,...seq(Math.ceil(length/size),i=>{
    const lo=i*size, hi=Math.min(length,lo+size), old=m, last=l, sum=u
    m=Math.max(m,...scores.slice(lo,hi))
    const alpha=Math.exp(old-m)
    const p=scores.map((s,j)=>j>=lo && j<hi?Math.exp(s-m):0)
    l=alpha*l+p.reduce((a,b)=>a+b,0)
    u=alpha*u+p.reduce((a,b,j)=>a+b*values[j],0)
    const row=(name,data)=>grid(name,8,data.map((v,j)=>cell(j>=length?'×':v,j>=lo&&j<hi)))
    return frame('第 '+(i+1)+' 块 · m = max('+old+', '+Math.max(...scores.slice(lo,hi))+') = '+m,
      '旧分母 '+fmt(last)+' 与旧分子 '+fmt(sum)+' 都乘 α = exp('+old+' − '+m+') = '+fmt(alpha)+'，再加上高亮块的指数和与加权和。× 表示被遮蔽的位置。',
      [['分母 ℓ',fmt(l)],['分子 u',fmt(u)],['输出 u / ℓ',fmt(u/l)]],
      [row('一行缩放后的分数',scores),row('对应的标量 V',values),row('已处理位置的权重 · 当前归一化结果',scores.map((s,j)=>j<hi?fmt(Math.exp(s-m)/l):'·'))])
  })]
}

function pages(size, shared){
  const frames=[], pool=seq(6,()=>0), refs=seq(6,()=>0), tables={A:[],B:[]}
  let changed=[]
  const snapshot=(label,note)=>{
    frames.push(frame(label,note,[['空闲页',refs.filter(x=>!x).length],['在用槽位',pool.reduce((s,x)=>s+x,0)],['共享页',refs.filter(x=>x>1).length]],
      [grid('物理块 P0–P5 · 使用量和引用数',3,pool.map((v,i)=>cell('P'+i+' · '+v+'/'+size+' ×'+refs[i],changed.includes(i)))),
       ...Object.entries(tables).map(([name,ids])=>grid('请求 '+name+' · 逻辑块 → 物理块',3,ids.length?ids.map((p,j)=>cell(j+' → P'+p,changed.includes(p))):[cell('空')]))]))
    changed=[]
  }
  function grow(key,n){
    const ids=tables[key]
    while(n--){
      if(!ids.length||pool[ids.at(-1)]===size){
        const p=refs.indexOf(0)
        if(p<0) throw new Error('物理页不足')
        refs[p]++; ids.push(p)
      }
      pool[ids.at(-1)]++; changed.push(ids.at(-1))
    }
  }
  function free(key){
    for(const p of tables[key]){
      if(--refs[p]===0)pool[p]=0
      changed.push(p)
    }
    tables[key]=[]
  }
  snapshot('等待请求','每页容量固定，分配时选择编号最小的空闲页。× 后是活跃引用数。')
  grow('A',size+1); snapshot('A 抵达','A 写满首块，再为一个 Token 分配第二块。')
  if(shared){ tables.B.push(0); refs[0]++; changed.push(0) }
  grow('B',shared?1:size+1); snapshot('B 抵达',shared?'首块内容相同，B 复用 P0。未满的尾块独立写入。':'关闭复用，B 必须为相同前缀再分配一页。')
  grow('A',size); snapshot('A 继续生成','先填满尾块再申请新页。相邻逻辑块可以落在不相邻的物理页。')
  free('A'); snapshot('A 结束','只归还引用数降到零的页。观察 B 的映射是否改变。')
  grow('B',size); snapshot('B 扩展','B 取得当前编号最小的空闲页。被复用的页可以位于更低的地址。')
  free('B'); snapshot('B 结束','全部页可再分配。这里忽略零引用页中仍可能保留的前缀索引。')
  return frames
}

function ring(n, operation){
  const data=seq(n,r=>seq(n,c=>r*10+c+1)), steps=[]
  const add=operation==='求和'
  function snapshot(title,send=[],reduce=false){
    const grids=data.map((row,r)=>grid('Rank '+r+(send.length?' · 发 C'+send[r]+' → R'+(r+1)%n:''),
      n,row.map((v,c)=>cell(v,c===send[(r+n-1)%n],'C'+c))))
    const snap=frame(title,send.length?'各卡同时发送上一步的一个分片。高亮标记收到的列，'+(reduce?'和本地同列做'+operation+'。':'直接用完整归约结果覆盖。'):'每行是一张卡，列从 C0 开始。每个分片只用一个数表示，选择下一步开始传输。',
      [['参与卡数',n],['每卡已发送',steps.length+' 片'],['每卡发送 / 张量',(steps.length/n).toFixed(2)]],grids)
    snap.send=send
    steps.push(snap)
  }
  snapshot('初始张量')
  for(let pass=0;pass<2;pass++) for(let i=0;i<n-1;i++){
    const send=seq(n,r=>(r+pass-i+n)%n)
    const values=send.map((c,r)=>data[r][c])
    send.forEach((c,r)=>{
      const dest=data[(r+1)%n]
      dest[c]=pass?values[r]:add?dest[c]+values[r]:Math.max(dest[c],values[r])
    })
    snapshot((pass?'All-Gather':'Reduce-Scatter')+' · 第 '+(i+1)+' 轮',send,!pass)
  }
  return steps
}

export const simulations = {
  warps: { fields:[field('每块线程数',[64,32,128]),field('SM 的 Warp 槽位',[4,8])], run:warps, goal:'将槽位从 4 调到 8，比较累计空闲。模型只有一个发射口，忽略寄存器、缓存和带宽限制。' },
  access:{fields:[field('步长（字）',[1,2,4,8,16,32,33]),field('起始偏移（字）',[0,1,4,7])], run:access, goal:'从步长 32 切到 33，比较最后一帧的 Bank 冲突和扇区数。扇区按 32 字节对齐，Bank 按 4 字节交错。'},
  tiles:{fields:[field('输出块边长',[2,1,4]),field('每步 K 深度',[2,1,4])],run:tiles, goal:'改变分块大小，检查最后的 C 和乘加总数是否变化。这里用 4 × 4 小矩阵演示，不推断硬件耗时。'},
  flash:{fields:[field('每块列数',[2,1,4]),field('本行可见列数',[8,7,5,3])],run:flash,goal:'在出现分数 4 的那一步暂停，想一想直接累加旧分母的后果。固定可见列数切换分块，核对最终输出。显示值取四位小数。'},
  pages:{fields:[field('每页 Token 数',[4,2,8]),field('完整前缀复用',['开启','关闭'])],run:(n,v)=>pages(n,v==='开启'),goal:'在 A 结束时暂停。先猜哪些页可以归还，再关闭前缀复用重复实验。这里展示活跃请求，不模拟淘汰顺序。'},
  ring:{fields:[field('GPU 数量',[4,3,2,5,6]),field('归约操作',['求和','最大值'])],run:ring,goal:'先跟踪 C0 到达哪一张卡，再观察它如何传遍整个环。这里用单个单向环，忽略协议开销与并行通道。'}
}
