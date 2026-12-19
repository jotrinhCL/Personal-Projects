// Pixel sprites drawn on integer grids. Build a single compound path per color.
function svg(grid, colors, width, height){
 let paths={};
 for(let [key,c] of grid){
  let [x,y]=key.split(',');
  let color=colors[c] || c;
  paths[color]=(paths[color]||'')+'M'+x+' '+y+'h1v1h-1Z';
 }
 return '<svg aria-hidden="true" viewBox="0 0 '+width+' '+height+'" shape-rendering="crispEdges">'+Object.entries(paths).map(([fill,d])=>'<path fill="'+fill+'" d="'+d+'"/>').join('')+'</svg>';
}
function sprite(pixels,palette={}){
 let grid=new Map();
 let rows=pixels.trim().split(/\s+/);
 rows.forEach((row,y)=>[...row].forEach((p,x)=>{if(p!=='.')grid.set(x+','+y,p)}));
 return svg(grid,{x:'currentColor',...palette},Math.max(...rows.map(r=>r.length)),rows.length);
}
export const cup=sprite(`
...............kkkkk....
..............kwwppk...
..............kwppdk...
.............kwwpdk....
.............kwppdk....
............kwppdk.....
....kkkkkkkkkkkkkkkk....
...kwwwwwwwwwwwwwwppk...
..kwpppppppppppppppddk..
..kddddddddddddddddddk..
...kkkkkkkkkkkkkkkkkk...
....kwwwwwwwwwwwwwwk....
....kwwooooooooooobk....
....kwyowwoooooooobk....
....kwyyyyyyyyyyyobk....
....kwyykkyyyykkyobk....
....kwyykkyyyykkyobk....
....kyrryykyykyyrrbk....
....kyyyyyykkyyyyobk....
....kyyyyyyyyyyyyobk....
....koyyyybbyyyybobk....
.....kobbbybyyybbbk.....
.....kokkoyyyobbybk.....
.....kobboykkobkkbk.....
.....kookkobbobbbbk.....
.....kbbbboobkkbbbk.....
......kkkkkkkkkkkk......
`,{k:'#2a113c',w:'#fffdf1',p:'#ff99c8',d:'#d14689',o:'#f6ad65',y:'#ffdb94',r:'#f57b88',b:'#b56853'});
export const icons={
 music:sprite('....xxxxxxxx ...xxxxxxxxx ...xx.....xx ...xx.....xx ...xx.....xx ...xx.....xx ...xx...xxxx .xxxx..xxxxx xxxxx..xxxxx xxxxx...xxx. .xxx........'),
 sound:sprite('.....x...... ....xx...x.. ...xxx....x. xxxxxx.x...x xxxxxx..x..x xxxxxx..x..x xxxxxx.x...x ...xxx....x. ....xx...x.. .....x......'),
 mute:sprite('.....x...... ....xx...... ...xxx.x...x xxxxxx..x.x. xxxxxx...x.. xxxxxx..x.x. ...xxx.x...x ....xx...... .....x......'),
 stats:sprite('........xxx ........xxx ....xxx.xxx ....xxx.xxx ....xxx.xxx xxx.xxx.xxx xxx.xxx.xxx xxx.xxx.xxx xxx.xxx.xxx xxx.xxx.xxx'),
 help:sprite('.xxxxxx. xxxxxxxx xx....xx ......xx ....xxxx ...xxxx. ...xx... ........ ...xx... ...xx...'),
 close:sprite('xx.....xx xxx...xxx .xxx.xxx. ..xxxxx.. ...xxx... ..xxxxx.. .xxx.xxx. xxx...xxx xx.....xx'),
 play:sprite('x....... xxx..... xxxx.... xxxxxx.. xxxxxxxx xxxxxx.. xxxx.... xxx..... x.......'),
 star:sprite('....y.... ....y.... ...ywy... ..ywwwy.. yywwwwwyy ..ywwwy.. ...ywy... ....y.... ....y....',{w:'#fffad9',y:'#ffcf53'}),
 calendar:sprite('..xx...xx.. ..xx...xx.. xxxxxxxxxxx xxxxxxxxxxx x.........x x.xx.xx.x.x x.........x x.xx.xx.x.x x.........x xxxxxxxxxxx'),
 clock:sprite('...xxxxx... .xx.....xx. .x...x...x. x....x....x x....x....x x....xxx..x x.........x x.........x .x.......x. .xx.....xx. ...xxxxx...'),
 cards:sprite('...xxxxxxxx ...x......x ...x......x xxxxxxxx..x x......x..x x......x..x x......xxxx x......x... x......x... xxxxxxxx...'),
 loop:sprite('..xxx.....xxx.. .xxxxx...xxxxx. xx...xx..x...xx xx....xxx....xx xx....xxx....xx xx...x..xx...xx .xxxxx...xxxxx. ..xxx.....xxx..'),
 trophy:sprite('..yyyyyyyyy.. yyywwyyyyyyyy y.ywyyyyyo..y y.ywyyyyyo..y .yywyyyyyoyy. ...yyyyyoo... ....oyyoo.... .....yyy..... .....oyo..... ...yyyyyyy... ..ooooooooo..',{y:'#ffcd45',o:'#ed873e',w:'#fffee3'})
};
export function logo(){
 const letters={
 R:['111111110','111111111','111000111','111000111','111000111','111111110','111111100','111011110','111001110','111000111','111000111'],
 a:['01111110','01111111','00000111','01111111','11100111','11100111','11111111','01111011'],
 r:['1110111','1111111','1111011','1110000','1110000','1110000','1110000','1110000'],
 i:['111','111','111','111','111','111','111','111'],
 T:['111111111','111111111','111111111','000111000','000111000','000111000','000111000','000111000','000111000','000111000','000111000'],
 e:['01111110','11111111','11100111','11111111','11110000','11100001','11111111','01111110']
 };
 const grid=new Map(), blobs=[];
 let offset=3;
 [...'RariTea'].forEach((l,index)=>{
  const rows=letters[l], left=offset, top=18-(rows.length*2-16);
  const block=[];
  rows.forEach((r,y)=>[...r].forEach((p,x)=>{
   if(p==='1')for(let i=0;i<2;i++)for(let j=0;j<2;j++)block.push([left+x*2+i,top+y*2+j]);
  }));
  blobs.push([block,index<4,top]);
  if(l==='i'){
   let heart=[];
   ['.111..111.','1111111111','1111111111','1111111111','.11111111.','..111111..','...1111...','....11....'].forEach((r,y)=>[...r].forEach((p,x)=>{if(p==='1')heart.push([left+x-2,y+7])}));
   blobs.push([heart,false,7]);
  }
  offset+=rows[0].length*2+[3,3,2,3,-2,3,0][index];
 });
 for(const [block] of blobs)for(const [x,y] of block)for(let i=-2;i<=2;i++)for(let j=-2;j<=6;j++)grid.set([x+i,y+j].join(), '#241034');
 for(const [block,cream,top] of blobs){
  const inside=new Set(block.map(p=>p.join()));
  for(const [x,y] of block)grid.set([x,y+3].join(),cream?'#b96786':'#a63375');
  for(const [x,y] of block){
   const edge=(n)=>!inside.has([x,y+n].join());
   const c=cream?['#ffffff','#fff5d9','#ffda9c','#f4af88']:['#ffd1e6','#ff91c5','#ff69aa','#f2509a'];
   const shade=edge(1)?3:edge(2)||y>30?2:edge(-1)||y===top+1?0:1;
   grid.set([x,y].join(),c[shade]);
  }
 }
 return '<div class="branding" role="img" aria-label="RariTea"><div class="mascot">'+cup+'</div>'+svg(grid,{},offset+3,41)+'<i>'+icons.star+'</i><i>'+icons.star+'</i><i>'+icons.star+'</i></div>';
}

// The fill height is exactly proportional to points. The clipped wave, pearl drops,
// and bubble trails move independently, keeping the cup outline and face still.
export function meter(value){
 const surface=85-value*.62;
 const beads=[[22,81],[31,80],[41,81],[51,80],[57,75],[35,73],[46,74],[25,73],[53,68],[41,67],[30,66],[21,65],[47,60],[36,59],[55,58]];
 const pearls=beads.slice(0,Math.ceil(value*.15)).map(([x,y],i)=>
  `<g transform="translate(${x},${y})"><g class="pearl" style="animation-delay:${i*.065}s">
   <path fill="#3b163a" d="M-2 -4h4v1h2v6h-2v1h-4v-1h-2v-6h2z"/><path fill="#915475" d="M-2 -2h2v2h-2z"/></g></g>`).join('');
 const bubbles=Array.from({length:8},(_,i)=>
  `<path class="bubble" style="animation-delay:-${i*.35}s;--rise:-${value*.55}px" fill="#fff2bc" d="M${18+i*6} 80h2v2h-2z"/>`).join('');
 return `<svg class="meter" viewBox="0 0 80 96" aria-hidden="true" shape-rendering="crispEdges">
 <defs><clipPath id="glass"><path d="M12 23H68L62 85H18Z"/></clipPath></defs>
 <ellipse cx="40" cy="90" rx="27" ry="3" fill="#130823"/>
 <path stroke="#1d0e32" stroke-width="4" fill="#ff86b7" d="M43 18L48 3H57L52 18Z"/>
 <path stroke="#ffdbdf" stroke-width="2" d="M47 16l4-11"/>
 <path d="M10 20H70L64 87H16Z" fill="#754886" stroke="#180c2b" stroke-width="4"/>
 <g clip-path="url(#glass)">
 <path fill="#513964" d="M10 23h60v64H10z"/>
 <g style="--level:${surface}px" class="liquid">
 <path fill="#ffa858" d="M0 1h90v90H0z"/>
 <path fill="#ffce84" d="M0 2h90v32H0z"/>
 <path fill="#fff0ba" class="wave" d="M-10 0q8 -3 16 0t16 0t16 0t16 0t16 0t16 0t16 0t16 0v4H-10Z"/>
 </g>${bubbles}${pearls}
 <path opacity=".55" fill="#fff" d="M15 26h3v11h-3zm1 13h3v5h-3zm46-12h2v14h-2z"/>
 </g>
 <path fill="#e25e98" stroke="#180c2b" stroke-width="4" d="M7 21v-5h3v-4h60v4h3v5z"/>
 <path fill="#ffc8da" d="M12 14h56v2H12z"/>
 <path fill="#311332" d="M25 45h5v7h-5zm25 0h5v7h-5zm-16 6h3v3h6v-3h3v4h-2v2h-8v-2h-2z"/>
 <path fill="#ff7898" d="M21 52h7v3h-7zm31 0h7v3h-7z"/>
 <path fill="#fff4d8" d="M25 45h2v2h-2zm25 0h2v2h-2z"/>
 </svg>`;
}
