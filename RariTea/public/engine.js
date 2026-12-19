import {questions} from './bank.js';

export const tiers = ['Common','Uncommon','Rare','Epic','Legendary'];
export const points = [10,25,50,75,100];
export const bank = Object.fromEntries(questions.map(q => [q.id,q]));
export const norm = s => s.normalize('NFKD').toLowerCase().replace(/đ/g,'d').replace(/[^\p{L}\p{N}]/gu,'');
const index = new Map();
for (const q of questions) {
  const aliases = new Map();
  for (const a of q.answers) {
    for (const v of [a.name, ...a.aliases]) aliases.set(norm(v), a);
  }
  index.set(q.id, aliases);
}
const suffixes = {
  dynasty:/dynasty$|朝$/, tea:/tea$|茶$/, town:/ca$|california$/, counties:/county$/,
  regions:/province$|省$|市$|自治区$/, cities:/city$|市$/, nails:/nails?$/, bart:/bartstation$|station$|bart$/,
  fest:/festival$/, air:/airlines?$/, malls:/mall$|shoppingcenter$/, mallsla:/mall$|shoppingcenter$/,
  grocery:/supermarket$|market$/, rave:/festival$/, boba:/bobatea$|boba$/, zodiac:/年$/
};
export function find(q,value){
  const aliases = index.get(q.id);
  let key = norm(value);
  const exact = aliases.get(key);
  if(exact) return exact;
  if(q.id==='uni') key=key.replace(/^universityofcalifornia/,'uc');
  if(q.id==='bart') key=key.replace(/^bart/,'');
  if(suffixes[q.id]) key=key.replace(suffixes[q.id],'');
  return aliases.get(key);
}
// Suggest only a single insertion, deletion, substitution or transposition. Never auto-submit.
export function suggest(q,value){
  const word = norm(value);
  if(word.length < 5 || !/^[a-z]+$/.test(word)) return;
  for(const [key,a] of index.get(q.id)) {
    if(Math.abs(key.length-word.length)>1) continue;
    let i=0;
    while(i<word.length && word[i]===key[i]) i++;
    if(word.slice(i+1)===key.slice(i) || word.slice(i)===key.slice(i+1)
      || word.slice(i+1)===key.slice(i+1)
      || word[i]===key[i+1] && word[i+1]===key[i] && word.slice(i+2)===key.slice(i+2)) return a;
  }
}
// Use the local civil clock, including the two DST transitions.
const pacific = new Intl.DateTimeFormat('sv-SE',{timeZone:'America/Los_Angeles',
  year:'numeric',month:'2-digit',day:'2-digit',hour:'2-digit',hourCycle:'h23'});
export function today(now=new Date()){
  const [date,hour]=pacific.format(now).split(' ');
  const midnight=Date.parse(date+'T00:00:00Z');
  return new Date(midnight-(Number(hour)<7?86400000:0)).toISOString().slice(0,10);
}

export function deal(seed){
  let n=0;
  for(const ch of seed+'-raritea') n=(Math.imul(n,31)+ch.charCodeAt(0))>>>0;
  function pick(list){
    n=(Math.imul(n,1664525)+1013904223)>>>0;
    return list.splice(Math.floor(n/4294967296*list.length),1)[0];
  }
  const result=[];
  // Lead with a local or ABG prompt. Use each category at most once.
  const packs=['bay','socal','ca','abg','bay','socal','ca','abg','intl','china'];
  const pool=questions.slice();
  while(packs.length){
    const group=pick(packs.length===10 ? packs.slice(0,4) : packs);
    if(!result.length) packs.splice(packs.indexOf(group),1);
    const q=pick(pool.filter(q=>q.pack===group));
    result.push(q.id);
    pool.splice(pool.indexOf(q),1);
  }
  return result;
}

// Pseudo-counts provide a playable estimate before a question has enough real responses.
// Compare the updated frequency to the same starter scale, without counting the current guess.
const weights=[8,3,1.2,0.5,0.16];
const starterStrength=3;
export function rank(q,a,counts={}){
  const total=q.answers.reduce((s,v)=>s+(counts[v.name]||0),0);
  const votes=counts[a.name]||0;
  const prior=q.answers.reduce((s,v)=>s+weights[v.tier],0);
  const frequency=(weights[a.tier]+votes/starterStrength)/(1+total/(prior*starterStrength));
  const tier=frequency>=5?0:frequency>=2?1:frequency>=0.8?2:frequency>=0.3?3:4;
  return {tier,earned:points[tier],votes,total};
}
