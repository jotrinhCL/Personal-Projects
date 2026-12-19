import { test } from 'node:test';
import assert from 'node:assert/strict';
import { questions,packs } from '../public/bank.js';
import { bank,norm,find,deal,rank,today,points,suggest } from '../public/engine.js';
import { makeServer } from '../server.js';

test('Every answer and alias is unambiguous within its prompt',()=>{
  assert.equal(Object.keys(bank).length,questions.length);
  assert.equal(new Set(questions.map(q=>norm(q.title))).size,questions.length);
  assert.equal(questions.filter(q=>q.pack==='intl').length*10,questions.length);
  for(const q of questions){
    assert.ok(packs[q.pack] && q.hint.length>0);
    assert.match(q.id,/^[a-z0-9]+$/);
    assert.ok(q.answers.length>=9);
    assert.equal(new Set(q.answers.map(a=>a.tier)).size,5);
    for(const a of q.answers){
      for(const v of [a.name,...a.aliases]){
        assert.ok(norm(v));
        assert.doesNotMatch(v,/[<>]/);
        assert.equal(find(q,v),a,q.id+': '+v);
      }
      assert.equal(rank(q,a).earned,points[a.tier]);
    }
  }
});
test('Known closed sets have expected sizes',()=>{
  for(const [key,size] of Object.entries({uni:10,zodiac:12,regions:31,town:101,counties:9,bart:50,oc:34})){
    assert.equal(bank[key].answers.length,size,key);
  }
});
test('One thousand ten-prompt games are balanced, seeded, unique and cover every category',()=>{
  const seen=new Set();
  for(let i=0;i<1000;i++){
    const list=deal(String(i));
    assert.deepEqual(list,deal(String(i)));
    assert.equal(new Set(list).size,10);
    const counts={};
    for(const id of list){
      seen.add(id);
      const pack=bank[id].pack;
      counts[pack]=(counts[pack]||0)+1;
    }
    assert.deepEqual(counts,{bay:2,socal:2,ca:2,abg:2,china:1,intl:1});
  }
  assert.equal(seen.size,questions.length);
});
test('Daily changes at 07:00 in both Pacific time zones, including DST Sundays',()=>{
  for(const [date,hour,previous] of [['2026-03-08',14,'2026-03-07'],['2026-11-01',15,'2026-10-31'],['2027-01-01',15,'2026-12-31']]){
    const time=Date.parse(date+'T'+hour+':00:00Z');
    assert.equal(today(new Date(time-1)),previous);
    assert.equal(today(new Date(time)),date);
  }
});
test('Equivalents, aliases, typo suggestions and unknown guesses',()=>{
  for(const [q,a,b] of [['apps','小红书','XHS'],['tea','Long Jing tea','龙井'],['viet','BÚN BÒ HUẾ','bbh'],['boba','Molly Tea','茉莉奶白'],['town','SJ','San José'],['uni','UCI','University of California Irvine'],['bart','BART Powell St Station','Powell']]){
    assert.ok(find(bank[q],a));
    assert.equal(find(bank[q],a),find(bank[q],b));
  }
  assert.equal(suggest(bank.town,'Berkeely').name,'Berkeley');
  assert.equal(find(bank.town,'unlisted xyz'),undefined);
  assert.equal(find(bank.town,'!!!'),undefined);
});
test('Rare guesses score more. Repeat answers lose value as crowds converge.',()=>{
  const q=bank.town, obscure=q.answers.at(-1), familiar=q.answers[0];
  assert.ok(rank(q,obscure).earned>rank(q,familiar).earned);
  assert.equal(rank(q,obscure,{[obscure.name]:100}).earned,10);
  assert.equal(rank(q,obscure,{[familiar.name]:100}).earned,100);
});
test('Server counts only canonical answers and never serves private files',async t=>{
  const server=makeServer(':memory:');
  await new Promise(ok=>server.listen(0,'127.0.0.1',ok));
  t.after(()=>server.close());
  const origin='http://127.0.0.1:'+server.address().port;
  const post=answer=>fetch(origin+'/api/votes',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({prompt:'town',answer})});
  assert.equal((await post('some random text')).status,400);
  assert.equal((await post('San Jose')).status,200);
  assert.deepEqual(await(await fetch(origin+'/api/votes')).json(),{town:{'San Jose':1}});
  for(const p of ['/server.js','/data/votes.sqlite','/.git/config']) assert.equal((await fetch(origin+p)).status,404);
  assert.equal((await fetch(origin+'/')).status,200);
});
