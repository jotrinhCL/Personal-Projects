import {bank,tiers,points,find,deal,today} from './engine.js';
import {packs} from './bank.js';
const app = document.querySelector('#app');
let list,round,score,timer;
function home(){
 app.innerHTML='<h1>Rari<span>Tea</span></h1><small>BAY AREA EDITION</small><section>Rarer answers score higher.<p>7 prompts · 25 seconds each</p><button id="start">▶ Play Daily</button><button id="more" class="alt">Unlimited</button></section>';
 document.querySelector('#start').onclick=()=>start(today());document.querySelector('#more').onclick=()=>start(String(Math.random()));
}
function start(seed){list=deal(seed); round=score=0; ask()}
function ask(){
 const q=bank[list[round]];
 app.innerHTML='<section><strong>'+(round+1)+'/7 · '+packs[q.pack]+' · <b>25</b>s</strong><h2>'+q.title+'</h2><p>'+q.hint+'</p><form><input autofocus placeholder="Type your answer…" required maxlength="80" autocomplete="off"><p id="err"></p><button>Lock in</button></form><button class="alt">Pass</button>'+score+' pts</section>';
 const box=app.querySelector('input');box.focus();
 const end=Date.now()+25000;
 timer=setInterval(()=>{if(Date.now()>=end)finish(null);else app.querySelector('b').textContent=Math.ceil((end-Date.now())/1000)},100);
 app.querySelector('.alt').onclick=()=>finish(null);
 app.querySelector('form').onsubmit=e=>{e.preventDefault(); const a=find(q,box.value);if(a)finish(a);else{document.querySelector('#err').textContent='Not in our list. Try again!';box.select()}};
 function finish(a){
  clearInterval(timer); const earned=a?points[a.tier]:0;score+=earned;round++;
  app.innerHTML='<section><strong>'+(a?tiers[a.tier]:'Miss')+'</strong><h2>'+(a?a.name:'No answer')+' · +'+earned+'</h2><p>Another idea · '+q.answers.at(-1).name+'</p>'+score+' / 700 pts<button>'+(round===7?'Play again':'Next prompt ▶')+'</button></section>';
  app.querySelector('button').onclick=round===7?home:ask;
 }
}
home();
