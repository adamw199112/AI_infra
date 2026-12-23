import { chromium } from 'playwright-core'
import { strict as assert } from 'node:assert'
import { readdirSync } from 'node:fs'

const base=process.env.TEST_URL || 'http://127.0.0.1:3000/AI_infra/'
const dist='docs/.vitepress/dist'
const urls=readdirSync(dist,{recursive:true}).filter(f=>f.endsWith('.html') && f!=='404.html')
  .map(f=>f.replace(/\\/g,'/').replace(/(^|\/)index\.html$/,'$1'))
const browser=await chromium.launch({executablePath:process.env.CHROMIUM_PATH || '/usr/bin/chromium'})
const page=await browser.newPage({locale:'zh-CN',permissions:['clipboard-read','clipboard-write']})
page.setDefaultTimeout(5000)
const errors=[]
page.on('pageerror',e=>errors.push(e.message))
page.on('console',m=>{if(m.type()==='error')errors.push([page.url(),m.text().slice(0,220)])})
page.on('response',r=>{if(r.status()>=400)errors.push([r.status(),r.url()])})
const $=s=>page.locator(s)
const goto=async path=>{
  await page.goto(base+path)
  await page.waitForSelector('main h1')
  await page.waitForSelector('.bar[data-ready=true]')
}
try {
  const anchors=new Map(), destinations=new Set()
  for(const width of process.env.INTERACTIONS ? [] : [1366,768,320,390]) {
    await page.setViewportSize({width,height:900})
    for (const path of urls) {
      await goto(path)
      await page.evaluate(()=>document.fonts.ready)
      const checks=await page.evaluate(()=>({
        overflow:document.documentElement.scrollWidth>innerWidth+1,
        images:[...document.images].every(i=>i.complete && i.naturalWidth),
        anchors:[...document.querySelectorAll('[id]')].map(n=>n.id),
        links:[...document.links].filter(a=>a.origin===location.origin).map(a=>a.href)
      }))
      assert.ok(!checks.overflow,`${width}: horizontal overflow on ${path}`)
      assert.ok(checks.images,`broken image: ${path}`)
      if(width===1366){
        anchors.set(base+path,checks.anchors)
        for(const link of checks.links)destinations.add(link)
        if(path.startsWith('articles/') && path.endsWith('.html')){
          assert.equal(await $('.diagram img').count(),1,path)
          assert.ok(await $('.prose .copy').count(),path)
          assert.ok(await $('.toc a').count()>2,path)
        }
      }
    }
    console.log(width,'px:',urls.length,'pages passed')
  }
  for(const dest of destinations){
    const [url,id]=dest.split('#')
    assert.ok(anchors.has(url),'missing page '+dest)
    if(id)assert.ok(anchors.get(url).includes(decodeURIComponent(id)),'missing anchor '+dest)
  }
  console.log('Local destinations checked:', destinations.size)
  await page.setViewportSize({width:390,height:844})
  await goto('')
  await $('.mobile').click()
  await $('nav a[href$="articles/"]').click()
  await $('.filters button').filter({hasText:'大模型推理'}).click()
  assert.equal(await $('.article-link').count(),2)
  await $('.search-trigger').click()
  await $('dialog input').fill('KV Cache')
  await $('dialog input').press('Enter')
  await page.waitForURL('**/articles/kv-cache.html')
  await $('.prose summary').click()
  assert.ok(await $('.prose details[open]').count())
  await $('.prose .copy').click()
  await page.waitForSelector('.copied')
  assert.match(await page.evaluate(()=>navigator.clipboard.readText()),/head_dim/)
  await $('.mark button').click()
  await page.reload()
  await page.waitForSelector('.mark button[aria-pressed="true"]')
  await $('.bar-actions button[aria-label*="深色"]').click()
  await page.reload()
  await page.waitForSelector('html.dark')
  await page.setViewportSize({width:1250,height:900})
  await page.keyboard.press('Control+k')
  await $('dialog input').fill('线程块')
  assert.ok(await $('.results a').count()>1)
  await page.keyboard.press('Escape')
  await page.waitForSelector('dialog',{state:'detached'})
  await goto('labs/memory.html')
  assert.equal(await $('output').innerText(),'17.04')
  await page.getByLabel('并发序列数').fill('5')
  assert.equal(await $('output').innerText(),'25.04')
  assert.ok(await $('.warn').count())
  await page.getByLabel('并发序列数').fill('0')
  assert.equal(await $('output').count(),0)
  await $('.inputs button').click()
  assert.equal(await $('output').innerText(),'17.04')
  await goto('labs/kv-cache.html')
  await page.getByLabel('每层 KV 头数').fill('8')
  assert.equal(await $('output').innerText(),'0.50')
  await goto('labs/roofline.html')
  assert.equal(await $('output').innerText(),'40')
  await page.getByRole('spinbutton').last().fill('80')
  assert.equal(await $('output').innerText(),'120')
  await goto('labs/architecture.html')
  await page.getByRole('button',{name:'Tensor Core'}).click()
  assert.match(await $('.results-card').innerText(),/矩阵运算单元/)
  await goto('')
  await $('a[href$="#practice"]').click()
  await page.waitForFunction(()=>document.querySelector('#practice')?.getBoundingClientRect().top<innerHeight)
  await goto('')
  await page.getByRole('button',{name:'第二期 · 进阶实战'}).click()
  assert.equal(await $('.topic-grid a').count(),6)
  await $('.topic-grid a[href$="#engine"]').click()
  await page.waitForFunction(()=>document.querySelector('#engine')?.getBoundingClientRect().top<innerHeight)
  await goto('articles/')
  assert.equal(await $('.article-link').count(),36)
  await $('.filters button').filter({hasText:'Triton 算子'}).click()
  assert.equal(await $('.article-link').count(),4)
  await goto('labs/')
  assert.equal(await $('.lab-card').count(),10)
  await page.setViewportSize({width:320,height:844})
  for (const id of ['warps','access','tiles','flash','pages','ring']) {
    await goto('labs/'+id+'.html')
    const slider = $('.walk input')
    const initial = await $('.walk .scene').innerText()
    await page.getByRole('button',{name:'下一步'}).click()
    assert.equal(await slider.inputValue(),'1',id)
    await page.getByRole('button',{name:'上一步'}).click()
    assert.equal(await slider.inputValue(),'0',id)
    await page.getByRole('button',{name:'播放',exact:true}).click()
    await page.waitForFunction(()=>document.querySelector('.walk input').value!=='0')
    await page.getByRole('button',{name:'暂停'}).click()
    await slider.press('End')
    assert.equal(await slider.inputValue(),await slider.getAttribute('max'))
    assert.notEqual(await $('.walk .scene').innerText(),initial)
    for (const select of await $('.walk select').all()) {
      await select.selectOption({index:1})
      assert.equal(await slider.inputValue(),'0')
      await slider.press('End')
    }
    assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1),id)
    await page.getByRole('button',{name:'重置'}).click()
    assert.equal(await slider.inputValue(),'0')
    assert.equal(await $('.walk .scene').innerText(),initial)
  }
  console.log('Second learning path and six interactive labs passed.')
  assert.deepEqual(errors,[])
  console.log('Interactions, navigation, article progress and theme passed.')
} finally {
  await browser.close()
}
