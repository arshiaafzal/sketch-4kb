"""Resample every drawing once, in parallel: runs/{cat}_{split}.npz with X [N,16,24,2], M [N,16]"""
from lib import *
from multiprocessing import Pool
def job(a):
    c, split, lo, hi = a; d = np.load(f"{HERE}/data/{c}.npz", encoding="latin1", allow_pickle=True)[split][lo:hi]
    sk = [s for s in map(strokes_of, d) if 2 <= len(s) <= SMAX and sum(map(ink, s)) > 0]; X, M = pack(sk); return X.numpy().astype(np.float32), M.numpy()
if __name__ == "__main__":
    jobs = [(c, "train", a, a + 2500) for c in CATS for a in range(0, 70000, 2500)] + [(c, s, 0, 2500) for c in CATS for s in ("valid", "test")]
    with Pool(40) as p: out = p.map(job, jobs, chunksize=1)
    for c in CATS:
        for sp in ("train", "valid", "test"):
            r = [o for o, j in zip(out, jobs) if j[0] == c and j[1] == sp]; np.savez(f"{HERE}/runs/{c}_{sp}.npz", X=np.concatenate([a for a, _ in r]), M=np.concatenate([b for _, b in r]))
