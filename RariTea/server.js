import {createServer} from 'node:http';
import {readFile} from 'node:fs/promises';
import {extname} from 'node:path';
const types={'.png':'image/png','.svg':'image/svg+xml','.ttf':'font/ttf','.html':'text/html','.js':'text/javascript','.css':'text/css'};
createServer(async (req,res)=>{
 const raw=req.url.split('?')[0],path=raw==='/'?'/index.html':raw;
 try{
 if(!/^\/(assets\/)?[\w-]+\.\w+$/.test(path)) throw Error();
 const file=await readFile(new URL('./public'+path,import.meta.url));
 res.writeHead(200,{'Content-Type':(types[extname(path)]||'text/plain'),'Cache-Control':'no-cache'}); res.end(file);
 }catch{res.writeHead(404);res.end('Not found')}
}).listen(3000,'0.0.0.0');
