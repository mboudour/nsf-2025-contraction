"""Simulation check of the sampled-alternatives offset used in the hyperevent model.
Events are drawn from a full-risk-set model P(S) ~ exp(b_act*mean log activity + b_z*mean z)
over all sets of size k (by sampling-importance-resampling from 8,000 candidate draws), controls are
drawn with the sampler of step6c (independent PPS draws, redrawn on repeats), and the conditional
logit is fitted with and without the offset -sum log p_m. Output: data/results3/O_offset_simulation.csv
"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
import step6b_revision as B

rng = np.random.default_rng(7)
N = 400
act = rng.lognormal(0, 1.2, N)
p = act / act.sum()
lact = np.log(act)
z = rng.normal(0, 1, N)
beta = np.array([0.5, 1.0])
out = []
for rep in range(20):
    print('rep', rep, flush=True)
    rows = []
    for e in range(1500):
        k = rng.integers(2, 5)
        s = rng.choice(N, size=(8000, k), replace=True, p=p)
        ss = np.sort(s, 1)
        cand = s[(np.diff(ss, axis=1) > 0).all(1)]
        f = np.c_[lact[cand].mean(1), z[cand].mean(1)]
        logq = np.log(p[cand]).sum(1)
        w = f @ beta - logq
        w = np.exp(w - w.max()); w /= w.sum()
        obs = cand[rng.choice(len(cand), p=w)]
        sets = [obs]
        while len(sets) < 11:
            s = rng.choice(N, size=k, replace=True, p=p)
            if len(set(s)) == k:
                sets.append(s)
        for j, s in enumerate(sets):
            rows.append((e, int(j == 0), lact[s].mean(), z[s].mean(), -np.log(p[s]).sum()))
    d = np.array(rows)
    for corr in ["corrected", "uncorrected"]:
        off = d[:, 4] if corr == "corrected" else np.zeros(len(d))
        b, V, okk = B.clogit(d[:, 1], d[:, 2:4], d[:, 0], off)
        out.append(dict(rep=rep, model=corr, b_act=b[0], b_z=b[1], se_act=np.sqrt(V[0, 0]), se_z=np.sqrt(V[1, 1])))
O = pd.DataFrame(out)
O.to_csv("data/results3/O_offset_simulation.csv", index=False)
print("true b_act=0.5, b_z=1.0")
print(O.groupby("model")[["b_act", "b_z", "se_act", "se_z"]].agg(["mean", "std"]).round(3).to_string())
