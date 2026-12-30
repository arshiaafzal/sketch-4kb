"""Google's released Sketch-RNN decoders (512 LSTM units, one per category; 'everything' has 1024), batched in PyTorch.
complete(model, prefixes, temperature) continues half-finished drawings."""
import json, base64, torch
from lib import *
class SRNN:
    def __init__(s, name, dev):
        info, dims, w = json.load(open(f"{HERE}/srnn_models/{name}.gen.json")); s.dev = dev; s.scale = info["scale_factor"]; s.info = info
        W = [torch.tensor(np.frombuffer(base64.b64decode(x), dtype="<i2").astype(np.float32).reshape(d) * 10 / 32767, device=dev) for x, d in zip(w, dims)]
        s.ow, s.ob, s.xh, s.hh, s.b = W; s.n = s.hh.shape[0]; s.params = sum(x.numel() for x in W); s.bytes = 2 * s.params
    def step(s, x, c, h):
        i, j, f, o = (x @ s.xh + h @ s.hh + s.b).chunk(4, 1); c = c * torch.sigmoid(f + 1) + torch.sigmoid(i) * torch.tanh(j); return c, torch.tanh(c) * torch.sigmoid(o)
    @torch.no_grad()
    def complete(s, pre, temp=.3, maxlen=150, seed=0):
        """pre: list of (strokes, pen_down). returns list of new strokes in the same coordinates. Input is thinned like the training data (RDP, epsilon 2)."""
        g = torch.Generator(device=s.dev); g.manual_seed(seed); B = len(pre); seqs = []; last = []
        for st, down in pre:
            q = [[0, 0, 1, 0, 0]]; p = None
            for k, a in enumerate(st):
                for t, v in enumerate(a):
                    if p is None: p = v; continue
                    up = t == len(a) - 1 and not (down and k == len(st) - 1); q.append([(v[0] - p[0]) / s.scale, (v[1] - p[1]) / s.scale, 1 - up, up, 0]); p = v
            seqs.append(q); last.append(p)
        n = torch.tensor([len(q) for q in seqs], device=s.dev); T = int(n.max()); X = torch.zeros(B, T, 5, device=s.dev)
        for i, q in enumerate(seqs): X[i, :len(q)] = torch.tensor(q, dtype=torch.float32)
        c = torch.zeros(B, s.n, device=s.dev); h = c.clone()
        for t in range(T): c2, h2 = s.step(X[:, t], c, h); m = (t < n)[:, None]; c = torch.where(m, c2, c); h = torch.where(m, h2, h)
        out = []; done = torch.zeros(B, dtype=torch.bool, device=s.dev); dt = .5 + .5 * temp
        for t in range(maxlen):
            z = h @ s.ow + s.ob; pen, (pi, mx, my, sx, sy, co) = z[:, :3], z[:, 3:].chunk(6, 1)
            k = torch.multinomial(torch.softmax(pi / dt, 1), 1, generator=g); e = torch.multinomial(torch.softmax(pen / dt, 1), 1, generator=g)[:, 0]
            r = torch.tanh(co).gather(1, k); a, b = torch.randn(2, B, 1, device=s.dev, generator=g)
            dx = mx.gather(1, k) + sx.gather(1, k).exp() * temp ** .5 * a; dy = my.gather(1, k) + sy.gather(1, k).exp() * temp ** .5 * (r * a + (1 - r * r).sqrt() * b)
            done = done | (e == 2); x = torch.cat([dx, dy, (e[:, None] == torch.arange(3, device=s.dev)).float()], 1); out.append(torch.cat([x, done[:, None].float()], 1))
            if done.all(): break
            c, h = s.step(x, c, h)
        out = torch.stack(out, 1).cpu().numpy(); res = []
        for i, (st, down) in enumerate(pre):
            p = np.array(last[i], float); cur = [p.copy()] if down else []; new = []
            for v in out[i]:
                if v[5]: break
                p = p + v[:2] * s.scale; cur.append(p.copy())
                if v[3]: new.append(np.array(cur)); cur = []
            if len(cur) > 1: new.append(np.array(cur))
            res.append(new)
        return res
