import {createServer} from 'node:http';
import {readFileSync} from 'node:fs';
const content={'/':readFileSync('index.html'),'/app.js':readFileSync('app.js')};
createServer((req,res)=>{
 if(!Object.hasOwn(content,req.url)){res.writeHead(404);res.end();return}
 res.setHeader('Content-Type',req.url==='/'?'text/html; charset=utf-8':'text/javascript');
 res.end(content[req.url]);
}).listen(8080,'127.0.0.1',()=>console.log('http://127.0.0.1:8080'));
