"""Turn integer figures into a standalone JavaScript program.   python3 build.py figs.pt out.js A|B
A: one character per harmonic (x and y in base 11), strokes and figures split by two marks. tiny decoder.   B: adaptive arithmetic coder.
Everything the program knows is inside the file; its size is the number that counts."""
import sys, os, torch
N0 = .4
class Enc:
    """range coder, 7 bits per output character; the adaptive bit counts mirror the decoder in the program exactly"""
    def __init__(s): s.low, s.r, s.n, s.P = 0, 1, 0, {}
    def bit(s, c, b):
        while s.r < 1000000: s.r *= 128; s.low *= 128; s.n += 1
        a = s.P.setdefault(c, [N0, N0]); m = int(s.r * a[0] / (a[0] + a[1]))
        if b: s.low += m; s.r -= m
        else: s.r = m
        a[b] += 1
    def num(s, c, v):
        v += 16; t = 1
        for k in range(4, -1, -1): b = v >> k & 1; s.bit((c, t), b); t = 2 * t + b
    def text(s):
        cut = next(c for c in range(5, -1, -1) if -(-s.low // 128 ** c) * 128 ** c < s.low + s.r); v = -(-s.low // 128 ** cut) * 128 ** cut; d = []      # any number inside the final interval will do
        for _ in range(s.n): d.append(v % 128); v //= 128
        return "".join(map(chr, d[::-1]))
def esc(t):
    o = ""
    for i, ch in enumerate(t): o += "\\\\" if ch == "\\" else "\\`" if ch == "`" else "\\r" if ch == "\r" else "\\$" if ch == "$" and t[i + 1:i + 2] == "{" else ch
    return o
def encodeB(figs):
    """stroke = 12 integers: middle, 4 vibration modes, chord (x,y each)"""
    e = Enc()
    for g in figs:
        for j, s in enumerate(g):
            for h, v in enumerate(s[:2] + s[4:] + s[2:4]): e.num(h, int(v))
            e.bit((12, 16), int(j < len(g) - 1))
    return e.text()
def encodeA(figs):
    out = []
    for g in figs:
        q = []
        for s in g:
            while len(s) > 2 and s[-1] == s[-2] == 0: s = s[:-2]
            assert all(-5 <= v <= 5 for v in s), s; q.append("".join(chr(s[i] + 5 + 11 * (s[i + 1] + 5)) for i in range(0, len(s), 2)))
        out.append("~".join(q))
    return "|".join(out)
DEC = dict(B="W=`%s`;P={};i=x=0;r=1;U=[...Array(12).keys()];N=h=>{for(v=h<12||16;v<32;v+=v+b){for(;r<1e6;r*=128)x=x*128+W.charCodeAt(i++);a=P[[h,v]]||=[.4,.4];m=r*a[0]/(a[0]+a[1])|0;b=x<m?(r=m,0):(x-=m,r-=m,1);a[b]++}return v-48};for(G=[];G.push(g=[])<%d;)for(;g.push(U.map(N)),N(12)+16;);p=(s,t)=>(w=[0,0],s.map((c,j)=>w[j%%2]+=c*(j<2||(j>9?t-.5:Math.sin((j>>1)*3.14*t)))),w[0]*=q,w);",
           A="G=`%s`.split`|`.map(g=>g.split`~`);U=[...Array(12).keys()];p=(s,t)=>(w=[0,0],[...s].map((c,h)=>{c=c.charCodeAt();t_=h>1?Math.sin(--h*3.14*t):h?t-.5:1;w[0]+=(c%%11-5)*t_*q;w[1]+=((c/11|0)-5)*t_}),w);")
FIT = "F=S=>{D=X=Y=0;Z=E=[];e=S.length-1;S.map((s,k)=>{s.L=1e-9;s.map(([x,y],i)=>{i&&(s.L+=Math.hypot(x-a,y-b));X+=a=x;Y+=b=y;E=[...E,[s,k,s.L,x,y]]})});n=E.length;for(g of G)for(f=g[e]&&1;f>.2;f-=.15)for(q of[-1,1])A=B=C=V=0,E.map(([s,k,l,x,y])=>{[a,b]=p(g[k],l/s.L*(k<e||f));A+=a;B+=b;V+=a*a+b*b+KAP;C+=a*x+b*y}),V-=(A*A+B*B)/n,C=(C-(A*X+B*Y)/n)/V,C>0&C*C*V>D&&(D=C*C*V,"
DRAW = dict(smooth="I=k=>u=>([x,y]=p(g[k],k>e?u/11:f+u/11*(1-f)),[x*C+(X-A*C)/n,y*C+(Y-B*C)/n]),[x,y]=I(e)(0),K=a-x,J=b-y,Z=g.flatMap((s,k)=>k<e+(f==1)?[]:[U.map(I(k)).map(([x,y],u)=>(u=k>e?0:1-u/11,[x+K*u,y+J*u]))]));return Z}",
            plain="Z=g.flatMap((s,k)=>k<e+(f==1)?[]:[U.map(u=>u||k>e?([x,y]=p(s,k>e?u/11:f+u/11*(1-f)),[x*C+(X-A*C)/n,y*C+(Y-B*C)/n]):S[e].at(-1))]));return Z}")
def program(figs, kind="B", draw="smooth", kap=1):
    w = esc(encodeA(figs) if kind == "A" else encodeB(figs)); fit = FIT.replace("KAP", str(kap))
    if draw == "smooth": fit = fit.replace("n=E.length;", "n=E.length;[H,Q]=[a,b];"); dr = DRAW[draw].replace("K=a-x,J=b-y", "K=H-x,J=Q-y")
    else: dr = DRAW[draw]
    return (DEC[kind].replace("t_", "z") % ((w, len(figs) + 1) if kind == "B" else (w,))) + fit + dr, len(w)
def figs_of(path):
    d = torch.load(path); th, MT = d["th"].long(), d["MT"]; return [[th[k, s].reshape(-1).tolist() for s in range(MT.shape[1]) if MT[k, s]] for k in range(len(th))]
def kappa(path): d = torch.load(path); return round((d.get('sig', d['step']) / d['step']) ** 2)
def write(figs, out, kind="B", draw="smooth", kap=1):
    src, w = program(figs, kind, draw, kap); open(out, "w", newline="").write(src); n = os.path.getsize(out); print(out, n, "bytes; code", n - w, "data", w, "figures", len(figs), "strokes", sum(map(len, figs)), flush=True); return n
if __name__ == "__main__": a = sys.argv; write(figs_of(a[1]), a[2], a[3], a[4], kappa(a[1]))
