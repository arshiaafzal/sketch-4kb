"""Symbolic regression (PySR) on where and how big the next stroke is, and on how curvature continues. .venv_sr/bin/python sr_laws.py TARGET"""
import sys, json
from pysr import PySRRegressor
import numpy as np
z = np.load("runs/sr_data.npz"); name = sys.argv[1]; X = z["X_" + name]; y = z["y_" + name]; names = [str(v) for v in z["n_" + name]]
rng = np.random.default_rng(0); i = rng.permutation(len(X)); tr, te = i[:3000], i[3000:13000]
m = PySRRegressor(niterations=40, populations=16, population_size=40, maxsize=17, binary_operators=["+", "-", "*", "/", "max", "min"], unary_operators=["abs", "square"], elementwise_loss="L1DistLoss()", procs=8, parallelism="multithreading", progress=False, verbosity=0, temp_equation_file=True, timeout_in_seconds=150, batching=True, batch_size=500, model_selection="best")
m.fit(X[tr], y[tr], variable_names=names); out = []
base = np.abs(y[te] - np.median(y[tr])).mean()
for r in m.equations_.itertuples():
    e = np.abs(m.predict(X[te], index=r.Index) - y[te]).mean(); out.append((int(r.complexity), str(r.equation), round(float(1 - e / base), 3)))
json.dump(out, open(f"runs/sr_{name}.json", "w"), indent=0); print(name, "held-out: share of absolute error removed, against predicting the median"); [print("  ", *o) for o in out]
