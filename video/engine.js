// the same input cleaning and stroke-by-stroke loop as demo.html, but synchronous
function thin(s,e){if(s.length<3)return s.length<2?[s[0],s[0]]:s;const[a,b]=[s[0],s[s.length-1]],L=Math.hypot(b[0]-a[0],b[1]-a[1]);let m=0,k=0;s.forEach((p,i)=>{const d=L<1e-6?Math.hypot(p[0]-a[0],p[1]-a[1]):Math.abs((b[0]-a[0])*(a[1]-p[1])-(a[0]-p[0])*(b[1]-a[1]))/L;if(d>m)m=d,k=i});return m>e?[...thin(s.slice(0,k+1),e).slice(0,-1),...thin(s.slice(k),e)]:[a,b]}
function clean(st){const p=st.flat(),r=k=>Math.max(...p.map(q=>q[k]))-Math.min(...p.map(q=>q[k])),e=Math.max(1,Math.max(r(0),r(1))*2/255);return st.map(s=>thin(s.map(q=>[q[0],q[1]]),e))}
const near=(p,q)=>Math.hypot(p[0]-q[0],p[1]-q[1])<1e-3;
function ask(ink){return (F(clean(ink))||[]).filter(s=>s.length&&s.every(q=>isFinite(q[0]+q[1])))}
// returns the strokes the program adds, one call per stroke, each fed back
function finish(ink){const S=ink.map(s=>s.slice()),out=[];for(let k=0;k<20;k++){const l=S[S.length-1],p=l[l.length-1];let r=ask(S);if(out.length)r=r.filter(s=>!near(p,s[0]));if(!r.length)break;out.push(r[0]);if(near(p,r[0][0]))S[S.length-1]=[...l,...r[0].slice(1)];else S.push(r[0])}return out}
