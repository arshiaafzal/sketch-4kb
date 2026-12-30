F=S=>{let a=S.flat().map(p=>p[0]),m=Math.min(...a)+Math.max(...a);return S.map(s=>s.map(([x,y])=>[m-x,y]))}
