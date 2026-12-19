import {questions} from './bank.js';
export const tiers=['Common','Uncommon','Rare','Epic','Legendary'];
export const points=[10,25,50,75,100];
export const bank=Object.fromEntries(questions.map(q=>[q.id,q]));
export const norm=s=>s.normalize('NFKD').toLowerCase().replace(/[^\p{L}\p{N}]/gu,'');
export function find(q,value) {
 const word = norm(value);
 return q.answers.find(a=>[a.name,...a.aliases].some(v=>norm(v)===word));
}
export function today(){
 return new Date().toLocaleDateString('sv-SE',{timeZone:'America/Los_Angeles'});
}
export function deal(seed,pack='mix'){
 let n=0;
 for(const ch of seed) n=(Math.imul(n,31)+ch.charCodeAt(0))>>>0;
 function take(arr){n=(Math.imul(n,1664525)+1013904223)>>>0; return arr.splice(Math.floor(n/4294967296*arr.length),1)[0]}
 const pool=questions.filter(q=>q.pack===pack||pack==='mix');
 const result=[];
 const order=pack==='mix'?['abg','intl','china','bay','abg','intl','china']:[];
 for(let i=0;i<7;i++){
   const p=order[i]||pack;
   const options=pool.filter(q=>q.pack===p);
   const q=take(options.length?options:pool.slice());
   result.push(q.id); pool.splice(pool.indexOf(q),1);
 }
 return result;
}
