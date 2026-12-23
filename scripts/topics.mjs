// Shared isometric geometry and per-topic illustrations.
import { writeFileSync } from 'node:fs'
const times = (n, fn) => Array.from({length:n}, (_,i)=>fn(i)).join('')
const palettes = {
  foundations:['#d9fff2','#68e5ba','#13ba88','#058660'],
  gpu:['#dbeeff','#8bc5ff','#4593f4','#235bc8'],
  optimization:['#f0e7ff','#c4abff','#9367f4','#6b41d4'],
  training:['#fff3d6','#ffcf7a','#ff9c34','#d46b08'],
  inference:['#defdfc','#71e3ea','#0ab8d4','#0783aa'],
  practice:['#ffeaea','#ffb5aa','#fc7768','#dc4250']
}
for(const [id, [a,b,c,d]] of Object.entries(palettes)){
  let s=`<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 140 126" fill="none" stroke-linejoin="round" stroke-linecap="round">
  <defs>
    <linearGradient id="top" x2="1" y2=".8"><stop stop-color="white"/><stop offset=".4" stop-color="${a}"/><stop offset="1" stop-color="${b}"/></linearGradient>
    <linearGradient id="left" x2=".7" y2="1"><stop stop-color="${a}"/><stop offset="1" stop-color="${b}"/></linearGradient>
    <linearGradient id="right" x2=".2" y2="1"><stop stop-color="${b}"/><stop offset="1" stop-color="${c}"/></linearGradient>
    <radialGradient id="shadow"><stop stop-color="${c}" stop-opacity=".33"/><stop offset="1" stop-color="${c}" stop-opacity="0"/></radialGradient>
  </defs>
  <ellipse cx="70" cy="94" rx="62" ry="25" fill="url(#shadow)"/>
  <path d="m4 77 62 33 67-36M8 55l62-33 66 35" stroke="${b}" stroke-dasharray="3 4" opacity=".7"/>
  <path d="M23 29h6m-3 -3v6m86 52h7m-3.5 -3.5v7" stroke="${c}"/>
  <circle cx="103" cy="19" r="2" fill="${b}"/><circle cx="22" cy="91" r="2" fill="${c}"/>`
  const iso=(x,y,body)=>{ s+=`<g transform="matrix(1 .52 -1 .52 ${x} ${y})">${body}</g>` }
  function tile(x,y,r,h,mode=0){
    const t=+(r*.52).toFixed(2)
    s+=`<g transform="translate(${x} ${y})" stroke="${mode?'#ffffff':c}" stroke-width=".85">
    <path d="M${-r} 0v${h}l${r} ${t}V${t}Z" fill="${mode?c:'url(#left)'}"/>
    <path d="M${r} 0v${h}l${-r} ${t}V${t}Z" fill="${mode?d:'url(#right)'}"/>
    <path d="M0 ${-t}L${r} 0 0 ${t} ${-r} 0Z" fill="${mode?b:'url(#top)'}"/></g>`
  }
  switch(id){
    case 'foundations':
      for(const [x,y] of [[70,36],[47,48],[93,48],[70,60]]) tile(x,y+24,21,21)
      for(const [x,y] of [[70,36],[47,48],[93,48],[70,60]]) tile(x,y-1,21,21,y===60)
      break
    case 'gpu':
      tile(70,65,53,12)
      for(const k of [-1,1]){
        s+=`<g transform="translate(70 100) scale(${k} 1) skewY(-27.5)">${times(8,i=>`<path d="M${6+5.7*i} 0l11 11v3" stroke="${d}" stroke-width="2.7"/>`)}</g>`
      }
      tile(70,59,53,8,1)
      tile(70,48,40,10)
      iso(70,48,times(16,i=>`<rect x="${-16+(i%4)*8}" y="${-16+Math.floor(i/4)*8}" width="7" height="7" fill="${i%3?c:b}"/>`))
      break
    case 'optimization':
      for(let i=0;i<3;i++){
        tile(70,78-i*22,47,6,i===1)
        iso(70,78-i*22,times(7,k=>`<path d="M-23 ${-17.25+k*5.75}h46M${-17.25+k*5.75} -23v46" stroke="${i===2?b:'white'}" stroke-width=".8"/>`))
      }
      break
    case 'training':
      s+='<path d="M70 21 23 46v34l46 25 48-26V46ZM23 46l46 26 48-26M69 72v33" stroke="'+c+'" stroke-width="2"/>'
      for(const [x,y] of [[70,23],[26,47],[114,47],[70,69],[26,77],[114,77],[70,99]])tile(x,y-5,14,14,y===69)
      break
    case 'inference':
      tile(70,76,49,9)
      tile(70,66,38,7,1)
      s+=`<path d="M80 9 39 62h24l-6 32 48-59H77Z" fill="${c}" stroke="${d}" stroke-width="1.4"/>
      <path d="M73 6 33 56h24l-4 32 45-57H70Z" fill="url(#top)" stroke="${c}" stroke-width="2"/>
      <path d="M22 49l13-16M94 70l18-24" stroke="${c}" stroke-width="2"/>`
      break
    case 'practice':
      for(const y of [73,51,29]){
        tile(70,y,38,17)
        s+=`<g transform="translate(37 ${y+7}) skewY(27.5)"><rect width="27" height="6" rx="2" fill="${c}"/><circle cx="5" cy="3" r="1.6" fill="white"/><circle cx="11" cy="3" r="1.6" fill="white"/></g>`
      }
      break
  }
  writeFileSync('docs/public/'+id+'.svg',s+'</svg>')
}
