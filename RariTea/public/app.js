import {bank, tiers, points, find, suggest, deal, today, rank} from './engine.js';
import {packs} from './bank.js';
import {logo, icons, meter} from './art.js';

const $ = sel => document.querySelector(sel);
const app = $('main'), dialog = $('dialog');
const memory = {};
function read(key, fallback) {
  try {return JSON.parse(localStorage.getItem('tea2-'+key)) ?? memory[key] ?? fallback;}
  catch {return memory[key] ?? fallback;}
}
function save(key,value) {
  memory[key]=value;
  try {localStorage.setItem('tea2-'+key,JSON.stringify(value));} catch { /* Private browsing */ }
}
let mode='Daily', sound=read('sound',true), audio, game, timer, page='home';
let history=read('history',{games:0,best:0,total:0,gold:0});
let votes={};
async function sync(){
  try {
    const r=await fetch('./api/votes');
    if(r.ok)votes=await r.json();
  } catch { /* Starter scores are always available. */ }
}
function ping(level=0) {
  if(!sound || !window.AudioContext) return;
  try {
    audio??=new AudioContext();
    if(audio.state==='suspended') audio.resume();
    [392,523,659,784,1047,1319].slice(0,1+level).forEach((freq,i)=>{
      const osc=audio.createOscillator(), gain=audio.createGain(), t=audio.currentTime+i*.105;
      osc.type='triangle';
      osc.frequency.value=freq;
      gain.gain.setValueAtTime(.08,t);
      gain.gain.exponentialRampToValueAtTime(.0001,t+.23);
      osc.connect(gain).connect(audio.destination);
      osc.start(t);osc.stop(t+.24);
    });
  } catch { /* Some browsers disable Web Audio. */ }
}
const button=(id,label,icon='',style='primary')=>
  `<button class="${style}" id="${id}">${icons[icon]||''}${label}</button>`;

function controls() {
  const tools=[['sound',sound?'sound':'mute',sound?'Mute sounds':'Enable sounds']];
  if(page==='home'||page==='summary')tools.push(['stats','stats','Statistics'],['help','help','How to play']);
  else tools.push(['quit','close','Leave game']);
  $('header').innerHTML=tools.map(([id,icon,title])=>
    `<button class="square" id="${id}" title="${title}" aria-label="${title}">${icons[icon]}</button>`).join('');
  $('#sound').onclick=()=>{sound=!sound;save('sound',sound);controls();ping(1)};
  if($('#quit'))$('#quit').onclick=()=>modal('Leave this game?',
    game.mode==='Daily'?'Your daily game is saved. The clock keeps running on an open prompt.':'Your progress in this game will be lost.',
    'Leave game',()=>{dialog.close();home()});
  if($('#stats'))$('#stats').onclick=()=>{
    const rows=[['Games played',history.games],['Personal best',history.best],['Average score',Math.round(history.total/(history.games||1))],['Legendary answers',history.gold]];
    modal('Your stats',rows.map(([label,value])=>`<div class="row"><span>${label}</span><strong>${value}</strong></div>`).join('')+'<hr>Saved on this browser.');
  };
  if($('#help'))$('#help').onclick=()=>modal('How to play',`
    <p>Type one answer per prompt. You have <strong>25 seconds</strong>. Try another guess if it’s missing from our list. A pass or timeout earns zero.</p>
    <p>Each game mixes the Bay Area, SoCal, ABG culture and China, including one Chinese international student prompt.</p>
    ${tiers.map((name,i)=>`<div class="row tier${i}"><span>${name}</span><span>+${points[i]}</span></div>`).join('')}
    <p>The rarer your answer, the higher the tea rises. Starter ratings adjust as this server collects valid guesses. Only accepted answers count.</p>
    <p>Daily resets at <strong>7 AM Pacific</strong>. Unlimited deals a fresh mix every time. English, Chinese and common aliases work where listed.</p>`);
}
function modal(title,body,action='Got it',callback=()=>dialog.close()){
  dialog.innerHTML=`<button class="close" aria-label="Close">${icons.close}</button>
    <h2 id="dialog-title">${title}</h2>${body}${button('confirm',action)}`;
  $('.close').onclick=()=>dialog.close();
  $('#confirm').onclick=callback;
  dialog.showModal();
}
function daily(){
  const saved=read('daily',null);
  return saved?.date===today() && saved.list?.length===10 && saved.list.every(id=>bank[id]) ? saved:null;
}
function home(){
  clearInterval(timer);
  page='home';controls();sync();
  app.innerHTML=`<div class="home">${logo()}
  <div class="edition">BAY AREA + SOCAL</div>
  <section class="panel menu">
    <h1 class="tagline">Rarer answers score more points!</h1>
    <div class="details"><span>${icons.cards}10 prompts</span><i></i><span>${icons.clock}25 sec each</span></div>
    <div class="toggle" role="group" aria-label="Game mode">
      ${button('daily','Daily','calendar','tab')}${button('unlimited','Unlimited','loop','tab')}
    </div>
    ${button('start','Start Game','play')}
  </section></div>`;
  function select(value){
    mode=value;
    for(const btn of document.querySelectorAll('.tab')) btn.setAttribute('aria-pressed',btn.textContent===mode);
    const active=mode==='Daily'&&daily();
    $('#start').innerHTML=icons.play+(active?(active.results.length===10?'View Results':'Resume Game'):'Start Game');
  }
  $('#daily').onclick=()=>select('Daily');
  $('#unlimited').onclick=()=>select('Unlimited');
  $('#start').onclick=start;
  select(mode);
}
function persist(){
  if(game.mode==='Daily' && game.date===today()) save('daily',game);
}
function start(){
  ping(1);
  const date=today();
  game=(mode==='Daily' && daily())||{date,mode,list:deal(mode==='Daily'?date:String(Math.random())),results:[],score:0};
  if(game.results.length===10)summary();
  else if(game.reveal)reveal();
  else ask();
}
function progress(){
  return `<div class="track" aria-hidden="true">${game.list.map((_,i)=>
    `<i class="${i<game.results.length?'done':i===game.results.length?'current':''}"></i>`).join('')}</div>`;
}
function ask(){
  clearInterval(timer);page='play';controls();
  const num=game.results.length, q=bank[game.list[num]];
  app.innerHTML=`<section class="panel play">
    <div class="row top"><span>${game.mode} · ${num+1} / 10</span><strong>${icons.trophy} ${game.score} pts</strong></div>
    ${progress()}
    <div class="row category"><span>${packs[q.pack]}</span><span id="time">${icons.clock}<b>25s</b></span></div>
    <h1>${q.title}</h1>
    <p>${q.hint}</p>
    <form>
      <input aria-label="Your answer" placeholder="Type your answer…" required maxlength="90" autocomplete="off" autocorrect="off" spellcheck="false" enterkeyhint="send">
      <div id="feedback" role="status"></div>
      ${button('lock','Lock In','play')}
    </form>
    ${button('pass','Pass this prompt','','plain')}
  </section>`;
  const input=$('input');
  game.deadline??=Date.now()+25000;
  persist();
  function finish(a){
    if(page!=='play'||game.results.length!==num)return;
    clearInterval(timer);
    const expired=Date.now()>=game.deadline;
    if(expired) a=null;
    const result={id:q.id,name:'',earned:0,tier:-1,reason:expired?'Time’s up':'Passed'};
    if(a){
      Object.assign(result,rank(q,a,votes[q.id]),{name:a.name});
      fetch('./api/votes',{method:'POST',headers:{'Content-Type':'application/json'},
        body:JSON.stringify({prompt:q.id,answer:a.name}),keepalive:true}).catch(()=>{});
    }
    game.score+=result.earned;
    game.results.push(result);game.reveal=true;game.deadline=null;
    if(game.results.length===10){
      history.games++;
      history.best=Math.max(game.score,history.best);
      history.total+=game.score;
      history.gold+=game.results.filter(r=>r.tier===4).length;
      save('history',history);
    }
    persist();ping(result.tier+1);reveal();
  }
  $('#pass').onclick=()=>finish(null);
  input.oninput=()=>$('#feedback').replaceChildren();
  $('form').onsubmit=e=>{
    e.preventDefault();
    if(Date.now()>=game.deadline)return finish(null);
    const answer=find(q,input.value);
    if(answer)return finish(answer);
    const match=suggest(q,input.value);
    const msg=$('#feedback');
    if(match){
      msg.innerHTML='<button type="button">Did you mean '+match.name+'?</button>';
      msg.firstChild.onclick=()=>finish(match);
    }else msg.textContent='Not on our list. Try another answer!';
    input.focus();input.select();
  };
  function tick(){
    const left=game.deadline-Date.now();
    if(left<=0)return finish(null);
    $('#time b').textContent=Math.ceil(left/1000)+'s';
    $('#time').classList.toggle('urgent',left<=5000);
  }
  input.focus({preventScroll:true});
  timer=setInterval(tick,100);tick();
}
function reveal(){
  page='reveal';controls();
  const r=game.results.at(-1),q=bank[r.id],n=game.results.length;
  const alternatives=q.answers.filter(a=>a.name!==r.name);
  const sample=alternatives[Math.floor(Math.random()*alternatives.length)];
  const info=!r.name?'No points this time':r.total?
    `${r.votes} of ${r.total} prior answers matched`:'Starter rarity · first answer here';
  app.innerHTML=`<section class="panel reveal">
    <div class="row top"><span>Prompt ${n} / 10</span><strong>${icons.trophy} ${game.score} pts</strong></div>
    <div class="result">
      <div class="drink">${meter(r.earned)}${r.tier>=2?'<i>'+icons.star+'</i><i>'+icons.star+'</i>':''}</div>
      <div class="award">
        <span class="tier${r.tier}">${tiers[r.tier]||r.reason}</span>
        <h1>${r.name||'Empty cup'}</h1>
        <strong>+${r.earned} pts</strong>
      </div>
    </div>
    <p>${info}</p>
    <p class="sample">${r.name?'Another answer':'One possible answer'} · <strong>${sample.name}</strong></p>
    ${button('next',n===10?'See Results':'Next Prompt','play')}
  </section>`;
  $('#next').onclick=()=>{
    game.reveal=false;persist();
    if(n===10)summary();else ask();
  };
}
function summary(){
  page='summary';controls();
  const dailyGame=game.mode==='Daily';
  const emoji=game.results.map(r=>['⬜','🟩','🟦','🟪','🟨'][r.tier]||'⬛').join('');
  app.innerHTML=`<section class="panel summary">
    <div class="kicker">${game.mode} · Bay Area + SoCal</div>
    <h1>${icons.trophy}${game.score} / 1000</h1>
    <div class="list">${game.results.map((r,i)=>`<div class="row tier${r.tier}"><span>${i+1}. ${r.name||r.reason}</span><span>+${r.earned}</span></div>`).join('')}</div>
    ${button('again',dailyGame?'Play Unlimited':'Play Again','play')}
    <div class="row">${button('share','Copy score','','plain')}${button('menu','Main menu','','plain')}</div>
  </section>`;
  $('#again').onclick=()=>{mode='Unlimited';sync();start()};
  $('#menu').onclick=home;
  $('#share').onclick=async()=>{
    const text='RariTea · '+game.mode+' · '+game.date+'\nBay Area + SoCal · '+game.score+'/1000\n'+emoji;
    try{await navigator.clipboard.writeText(text);if($('#share'))$('#share').textContent='Copied!'}
    catch{modal('Your score','<p class="copy"></p>');$('.copy').textContent=text}
  };
}
const sky=$('.scene');
for(let i=0;i<21;i++){
  const star=document.createElement('i');
  star.style.cssText=`left:${(i*37+13)%100}%;top:${(i*11+5)%42}%;animation-delay:-${i*.45}s`;
  sky.append(star);
}
home();
