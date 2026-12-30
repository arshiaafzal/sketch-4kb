// node run.js program.js prefixes.json out.json [every k-th of n]  -- calls the program's F(strokes, penDown) on every prefix
const fs=require('fs'),vm=require('vm'),[,,prog,inp,out,k=0,n=1]=process.argv
const src=fs.readFileSync(prog,'utf8'),F=vm.runInThisContext(src+';F'),P=JSON.parse(fs.readFileSync(inp)),R={}
// AR=1: strictly one stroke at a time; every new stroke is fed back as if the human had drawn it
const auto=p=>{let S=p.s.map(a=>a.map(b=>[...b])),o=[],own=0;for(let j=0;j<20;j++){let s=S[S.length-1],q=s[s.length-1],on=t=>Math.hypot(q[0]-t[0][0],q[1]-t[0][1])<1e-6,r=(F(S.map(a=>a.map(b=>[...b])))||[]).filter(t=>t.length&&!(own&&on(t)))[0];if(!r)break;o.push(r);on(r)?s.push(...r.slice(1)):S.push(r);own=1}return o}   // a stroke that starts at the pen continues it; a stroke the program drew is finished
let t=process.hrtime.bigint(),c=0,bad=0
P.forEach((p,i)=>{if(i%n!=k)return;c++;let r=[];try{r=process.env.AR?auto(p):F(p.s.map(a=>a.map(b=>[...b])),p.d)||[]}catch(e){if(!bad++)console.error(prog,'error on',i,e.message)}
 R[i]=r.map(s=>s.map(q=>[+(+q[0]).toFixed(2),+(+q[1]).toFixed(2)])).filter(s=>s.length&&s.every(q=>isFinite(q[0]+q[1])))})
fs.writeFileSync(out,JSON.stringify({ms:Number(process.hrtime.bigint()-t)/1e6/c,bad,R}))
