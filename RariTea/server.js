import {createServer} from 'node:http';
import {readFile,stat} from 'node:fs/promises';
import {mkdirSync} from 'node:fs';
import {DatabaseSync} from 'node:sqlite';
import {extname,resolve} from 'node:path';
import {fileURLToPath} from 'node:url';

const types={'.png':'image/png','.svg':'image/svg+xml','.ttf':'font/ttf','.html':'text/html','.js':'text/javascript','.css':'text/css'};
const bankFile=new URL('./public/bank.js',import.meta.url);
let revision,accepted;
async function acceptedAnswers(){
  const next=(await stat(bankFile)).mtimeMs;
  if(next!==revision){
    const {questions}=await import(bankFile.href+'?revision='+next);
    accepted=new Map(questions.map(q=>[q.id,new Set(q.answers.map(a=>a.name))]));
    revision=next;
  }
  return accepted;
}
export function makeServer(file){
  const db=new DatabaseSync(file);
  db.exec(`CREATE TABLE IF NOT EXISTS votes (
    prompt TEXT NOT NULL, answer TEXT NOT NULL, n INTEGER NOT NULL, PRIMARY KEY(prompt,answer)
  )`);
  const add=db.prepare(`INSERT INTO votes VALUES(?,?,1)
    ON CONFLICT(prompt,answer) DO UPDATE SET n=n+1`);
  const counts=db.prepare('SELECT * FROM votes');
  const server=createServer(async(req,res)=>{
    const path=req.url.split('?')[0];
    function json(status,body){
      res.writeHead(status,{'Content-Type':'application/json','Cache-Control':'no-store'});
      res.end(JSON.stringify(body));
    }
    try {
      if(path==='/api/votes' && req.method==='GET'){
        const rows=Object.create(null);
        for(const {prompt,answer,n} of counts.all()) (rows[prompt]??=Object.create(null))[answer]=n;
        return json(200,rows);
      }
      if(path==='/api/votes' && req.method==='POST'){
        if(req.headers['content-type']!=='application/json') return json(415,{error:'Expected JSON'});
        let body='';
        for await (const chunk of req) {
          body+=chunk;
          if(body.length>1024) return json(413,{error:'Too large'});
        }
        const {prompt,answer}=JSON.parse(body)??{};
        if(!(await acceptedAnswers()).get(prompt)?.has(answer)) return json(400,{error:'Unknown answer'});
        add.run(prompt,answer);
        return json(200,{ok:true});
      }
      const asset=path==='/'?'/index.html':path;
      if(!['GET','HEAD'].includes(req.method)||!/^\/(assets\/)?[\w-]+\.\w+$/.test(asset))return json(404,{error:'Not found'});
      const data=await readFile(new URL('./public'+asset,import.meta.url));
      res.writeHead(200,{'Content-Type':types[extname(asset)]||'text/plain','Cache-Control':'no-cache'});
      res.end(data);
    }catch(error){
      if(error.code==='ENOENT') return json(404,{error:'Not found'});
      if(error instanceof SyntaxError) return json(400,{error:'Invalid request'});
      console.error(error);
      json(500,{error:'Unavailable'});
    }
  });
  server.on('close',()=>db.close());
  return server;
}
if(resolve(process.argv[1])===fileURLToPath(import.meta.url)){
  const folder=new URL('./data/',import.meta.url);
  mkdirSync(folder,{recursive:true});
  const port=Number(process.env.PORT||3000);
  makeServer(fileURLToPath(new URL('votes.sqlite',folder))).listen(port,process.env.HOST||'0.0.0.0',
    ()=>console.log('RariTea listening on port '+port));
}
