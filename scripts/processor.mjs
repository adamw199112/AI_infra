// Draw the chip in three isometric slices. Run from the project root.
import { writeFileSync } from 'node:fs'

const repeat = (n, fn) => Array.from({length:n}, (_,i)=>fn(i)).join('')
function gradient(id, colors, dir='') {
  return `<linearGradient id="${id}" ${dir}>${colors.map((c,i)=>`<stop offset="${i/(colors.length-1)}" stop-color="#${c}"/>`).join('')}</linearGradient>`
}
const diag = 'x2=".87" y2=".75"'
let svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 780 480" fill="none">
<defs>
  ${gradient('base',['07967c','005e50','04332f'],diag)}
  ${gradient('case',['385957','1b3336','071e23'],diag)}
  ${gradient('black',['143537','061f22','0e4340','041a20','102f32'])}
  ${gradient('silver',['76a199','eefff5','89c2b9','effffb','529f96'])}
  ${gradient('glass',['67fde1','09d8ab','00ae7e'],diag)}
  ${gradient('mint',['42e6bb','00aa86','5fead0','00ad87','13e2af'])}
  <radialGradient id="aura"><stop stop-color="#01f4a5" stop-opacity=".95"/><stop offset="1" stop-color="#25ecab" stop-opacity="0"/></radialGradient>
  <radialGradient id="traces"><stop stop-color="white"/><stop offset=".55" stop-color="white"/><stop offset="1" stop-color="white" stop-opacity="0"/></radialGradient>
  <pattern id="grid" width="64" height="32" patternUnits="userSpaceOnUse"><path d="M0 0 64 32M0 32 64 0" stroke="#63b69d" stroke-width=".7" opacity=".32"/></pattern>
  <pattern id="silicon" width="18" height="18" patternUnits="userSpaceOnUse"><rect x=".5" y=".5" width="17" height="17" rx="1.5" fill="#33d5ad" fill-opacity=".1" stroke="#cafffa" stroke-opacity=".7"/><path d="M5 3v12M9 3v12M13 3v12" stroke="#ebfffc" opacity=".4"/></pattern>
  <filter id="blur" x="-50%" y="-80%" width="200%" height="260%"><feGaussianBlur stdDeviation="12"/></filter>
  <mask id="fade"><ellipse cx="390" cy="250" rx="412" ry="272" fill="url(#traces)"/></mask>
</defs>`
const add = str => { svg += str }
const plane = (y, shape) => `<g transform="matrix(.88 .45 -.88 .45 390 ${y})">${shape}</g>`
const square = (r, rx, fill, stroke='none', sw=1) =>
  `<rect x="${-r}" y="${-r}" width="${2*r}" height="${2*r}" rx="${rx}" fill="${fill}" stroke="${stroke}" stroke-width="${sw}"/>`
function layer(y,r,h,rx,top,side,edge) {
  const w = r*1.76 - rx*.51, foot = .9*r-rx*.26, d = rx*.54
  add(plane(y+h,square(r,rx,side,edge,.9)))
  add(`<path fill="${side}" transform="translate(390 ${y})" d="M${-w} 0v${h}q0 ${d*.6} ${d} ${d}L${-d} ${h+foot}q${d} ${d*.5} ${2*d} 0L${w-d} ${h+d}q${d} ${-d*.4} ${d} ${-d}V0Z"/>`)
  add(plane(y,square(r,rx,top,edge,1.4)))
}
const rotate = fn => repeat(4,i=>`<g transform="rotate(${90*i})">${fn(i)}</g>`)
function pins(y,r,n,h,color,size=3) {
  add([1,-1].map(k=>`<g transform="translate(390 ${y+r*.9}) scale(${k} 1) skewY(-27.1)">`+
    repeat(n,i=>`<rect x="${(13+i*(1.76*r-26)/(n-1)).toFixed(2)}" width="${size}" height="${h}" rx=".75" fill="${color}"/>`)+'</g>').join(''))
}
add('<g mask="url(#fade)"><rect width="780" height="480" fill="url(#grid)"/>')
for(const side of [-1,1]) {
  add(`<g transform="translate(390 0) scale(${side} 1)">`)
  for(let j=0;j<7;j++){
    const x=180+j*12, y=312-x*.5-j*12
    add(`<path d="M0 ${312-j*12} L${x} ${y} h42 l100 -50" stroke="#25aa8d" opacity=".52" stroke-width="1.25"/>
     <circle cx="${x+42}" cy="${y}" r="3" fill="#17c195"/>`)
  }
  for(let j=0;j<11;j++){
    const x=197+(j%4)*22, y=200+j*15
    add(`<path d="M95 ${y} H${x} l48 24 h130" stroke="#35b095" stroke-width="1.4" opacity=".6"/>
      <circle cx="${x+48}" cy="${y+24}" r="3" fill="#29c399"/>`)
  }
  for(let j=0;j<7;j++){
    const x=178-j*10, y=384+j*7
    add(`<path d="M0 ${y-x*.5} L${x} ${y} h65 l124 62" stroke="#26c098" opacity=".6"/>
      <circle cx="${x+65}" cy="${y}" r="3.2" fill="#15bf95"/>`)
  }
  add('</g>')
}
add('</g><ellipse cx="390" cy="333" rx="185" ry="82" fill="#126b52" opacity=".23" filter="url(#blur)"/>')
add(plane(339,square(130,14,'#067d58').replace('<rect','<rect opacity=".18" filter="url(#blur)"')))
layer(302,128,19,12,'url(#base)','url(#black)','#117b68')
pins(305,128,39,11,'url(#silver)',4)
add(plane(302,square(124,10,'none','#58deb9',1)+square(108,6,'none','#6bffd0',.6)+
 rotate(()=>repeat(22,i=>`<path d="M${i*10-105} -116 v14 l${i>10?-5:5} 5 v22" stroke="${i%3?"#2ac199":"#b1ffe1"}" stroke-width="1.5"/>
 <circle cx="${i*10-105}" cy="-116" r="2" fill="#afffe9"/>`)+
 repeat(6,i=>`<rect x="${i*30-87}" y="-123" width="21" height="9" rx="1" fill="#0a302d" stroke="#81dfba"/><path d="M${i*30-84} -122 v7m15 0v-7" stroke="#aecbc7" stroke-width="3"/>`)+
 '<circle cx="-112" cy="-112" r="5" fill="#051c21" stroke="url(#silver)" stroke-width="3"/>')))
layer(280,98,15,8,'#00aa82','#04695c','#26efbb')
add('<ellipse cx="390" cy="275" rx="257" ry="112" fill="url(#aura)"/>')
pins(256,103,25,34,'#00bf94',1)
pins(253,103,25,31,'#81ffdc',1.5)
add('<g opacity=".9">')
layer(221,114,26,10,'url(#glass)','url(#mint)','#aaffec')
add(plane(221,square(109,7,'url(#silicon)','#c0fff4')))
pins(225,114,50,18,'#81fbe7',1.15)
add('</g>')
add(plane(239,square(112,8,'none','#93ffea',1)))
add(plane(221,square(114,10,'none','#ecfffb',2)+square(100,4,'none','#b5fff4',1)))
add(plane(202,square(88,8,'#054e47').replace('<rect','<rect opacity=".55" filter="url(#blur)"')))
pins(167,87,21,36,'#90ffe7',1.5)
for(const [x,y] of [[200,221],[580,221],[390,321],[214,146],[566,146]]) {
  add(`<path d="M${x} ${y-62}v135" stroke="#17b897" stroke-width="1.1" stroke-dasharray="3 5" opacity=".68"/>`)
}
layer(157,96,16,8,'url(#base)','url(#black)','#74ffd3')
pins(160,96,32,11,'url(#silver)',3)
layer(127,101,28,11,'url(#case)','url(#black)','#26907a')
pins(133,101,31,17,'url(#silver)',3.8)
add(plane(127,square(99,10,'none','#568984',2)+square(84,6,'none','#728c82',.9)+
 rotate(()=>repeat(29,i=>`<path stroke="${i%3?"#679c8f":"#b2eddb"}" stroke-width="1.3" d="M${i*5.5-77} -95v7"/>`)+
 '<rect width="7" height="7" x="-92" y="-92" rx="2" fill="#a7d4c9"/>')))
layer(119,78,7,7,'url(#case)','url(#silver)','#86b6ad')
add(plane(119,square(74,4,'none','#779695',1.5)+square(68,3,'none','#688581',.7)+
 '<text y="13" text-anchor="middle" font-family="Arial, sans-serif" font-size="46" font-weight="bold" letter-spacing="-2" fill="#f4fffa">GPU</text>'+
 '<path d="M-18 30h36" stroke="#26e5ad" stroke-width="3"/>'))
for(const [x,y] of [[105,257],[256,58],[604,388],[688,213],[511,62],[122,396],[648,111],[161,156],[274,403]]) {
  add(`<path d="M${x-5} ${y}h10m-5 -5v10" stroke="#39b897" stroke-width="1.4" opacity=".72"/>`)
}
writeFileSync('docs/public/processor.svg', svg + '</svg>')
