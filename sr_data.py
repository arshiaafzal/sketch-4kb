"""Tables for symbolic regression. Frame of drawing so far: centre 0, half-size 1 per axis. p = previous stroke centre, q = the one before; w,h = previous half sizes; n = strokes so far; X,Y = next centre, W,H = next half sizes"""
from lib import *
out = {}; rows = []; turn = []
for c in CATS:
    X, M = cached(c, "train", 3000, 60000); X, M = X.numpy(), M.numpy(); rng = np.random.default_rng(1)
    for x, m in zip(X, M):
        n = int(m.sum())
        if n < 3: continue
        k = rng.integers(2, n); pre = x[:k].reshape(-1, 2); lo, hi = pre.min(0), pre.max(0); ce = (lo + hi) / 2; ha = np.maximum((hi - lo) / 2, 1e-3 + .05 * (hi - lo).max())
        bx = [((x[i].min(0) + x[i].max(0)) / 2 - ce) / ha for i in (k - 1, k - 2, k)]; hs = [np.ptp(x[i], 0) / 2 / ha for i in (k - 1, k - 2, k)]
        rows.append([*bx[0], *bx[1], *hs[0], *hs[1], k, ha[0] / (ha[0] + ha[1]), *bx[2], *hs[2]])
        s = x[rng.integers(0, n)]; d = np.diff(s, axis=0); L = np.hypot(*d.T)
        if L.sum() > .1 * np.ptp(x[:n].reshape(-1, 2), 0).max() and L.min() > 0:
            a = np.unwrap(np.arctan2(d[:, 1], d[:, 0])); j = rng.integers(5, len(a) - 1); g = s[0] - s[j]; r = np.hypot(*g) / L[0]; ang = (np.arctan2(g[1], g[0]) - a[j - 1] + np.pi) % (2 * np.pi) - np.pi
            turn.append([a[j - 1] - a[j - 2], a[j - 2] - a[j - 3], a[j - 1] - a[0], j, r, ang, a[j] - a[j - 1]])
R = np.array(rows, np.float32); T = np.array(turn, np.float32); T = T[np.abs(T[:, [0, 1, 6]]).max(1) < 2]; R = R[(np.abs(R[:, 10:]) < 6).all(1)]; print(R.shape, T.shape)
nm = "px py qx qy pw ph qw qh n a".split()
for i, t in enumerate("X Y W H".split()): out["X_" + t] = R[:, :10]; out["y_" + t] = R[:, 10 + i]; out["n_" + t] = nm
out["X_turn"] = T[:, :6]; out["y_turn"] = T[:, 6]; out["n_turn"] = "k1 k2 total i dist aim".split(); np.savez("runs/sr_data.npz", **out)
