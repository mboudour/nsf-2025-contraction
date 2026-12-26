"""Fifth-round analyses (results in data/results3).

  N  route outcomes as non-disjoint indicators: (a) any new award in a project
     with a base-window partner, (b) any new award in a project without one
     (solo or with new partners), whatever else the institution received.
  B  hyperevent model: stratum (project) bootstrap of the corrected model,
     pooled estimates across control draws (Rubin's rules), and all FY2025/FY2026
     interactions.

Usage: python scripts/step6e_revision5.py [n,b]
"""
import os
import sys
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(__file__))
from nsf_core import History, load  # noqa: E402
import step6b_revision as B  # noqa: E402
import step6c_revision3 as C  # noqa: E402
from step6_analysis import feats  # noqa: E402

RES = os.path.join("data", "results3")
FLEX, TIERX = B.FLEX, B.TIERX


def log(L, *x):
    s = " ".join(str(v) for v in x)
    print(s, flush=True)
    L.append(s)


def part_n(L):
    a, attr, proj = load()
    a = a[a["fy"].between(2011, 2026)].copy()
    hist = History(a, proj)
    d = C.frozen()
    mem = dict(zip(proj["project_id"], proj["members"]))
    flags = {}
    for (b, t), g in d.groupby(["base", "fy"]):
        H = hist.window(b + 1, 5)
        prior = defaultdict(set)
        for pr in H["pairs"]:
            x, y = tuple(pr)
            prior[x].add(y)
            prior[y].add(x)
        withp, without = set(), set()
        aw = a[a["fy"] == t][["inst_id", "project_id"]]
        for i, pid in zip(aw["inst_id"], aw["project_id"]):
            m = mem.get(pid, {i})
            if (set(m) - {i}) & prior.get(i, set()):
                withp.add(i)
            else:
                without.add(i)
        flags[(b, t)] = (withp, without)
    d["any_prior"] = [int(i in flags[(b, t)][0]) for i, b, t in zip(d["inst_id"], d["base"], d["fy"])]
    d["any_noprior"] = [int(i in flags[(b, t)][1]) for i, b, t in zip(d["inst_id"], d["base"], d["fy"])]
    c = d[(d.c25 == 1) | (d.c26 == 1)]
    log(L, "N non-disjoint route indicators among contraction rows:")
    log(L, c.groupby("fy")[["funded", "any_prior", "any_noprior"]].sum().assign(
        both=c.assign(b=c.any_prior * c.any_noprior).groupby("fy")["b"].sum()).to_string())
    net = ["lstrong", "ldistinct"]
    inter = net + ["pexp", "lprior"] + TIERX
    out = []
    for y in ["any_prior", "any_noprior"]:
        for lab, dd, fe in [("flexible", d, "fy_h"), ("instFE", d, "inst_id + fy_h"),
                            ("nonR1", d[d["tier"] != "R1"], "fy_h")]:
            fit, coef, cov, td = B.fit_lpm(dd, y, FLEX + net + TIERX, inter, ["c25", "c26"], fe, label=lab)
            for r in B.contrasts(coef, cov, f"{y}_{lab}", ["lstrong", "ldistinct"]):
                r["nobs"] = fit._N
                out.append(r)
    N = pd.DataFrame(out)
    N.to_csv(os.path.join(RES, "N_routes_nondisjoint.csv"), index=False)
    log(L, N.round(4).to_string(index=False))
    c26 = d[d.c26 == 1].copy()
    c26["strong_grp"] = pd.cut(c26["n_strong"], [-1, 0, 1, 3, 1e9], labels=["0", "1", "2-3", "4+"])
    h2 = d[(d.h == 2) & (d.fy <= 2024)].copy()
    h2["strong_grp"] = pd.cut(h2["n_strong"], [-1, 0, 1, 3, 1e9], labels=["0", "1", "2-3", "4+"])
    raw = pd.concat([h2.groupby(["tier", "strong_grp"], observed=True)["funded"].agg(["mean", "size"]).add_prefix("hist_"),
                     c26.groupby(["tier", "strong_grp"], observed=True)["funded"].agg(["mean", "size"]).add_prefix("fy26_")], axis=1)
    raw.to_csv(os.path.join(RES, "N_raw_gradient.csv"))
    log(L, "\nN raw share funded by tier and strong-tie partners (historical two years ahead vs FY2026):")
    log(L, raw.round(3).to_string())


def build_draw(a, attr, proj, hist, seed, w=5, k_ctrl=10, funded_only=False):
    ev = proj[(proj["k"] >= 2) & proj["fy"].between(2011 + w, 2026)]
    dir_act = a.groupby(["fy", "dirAbbr", "inst_id"]).size()
    rng = np.random.default_rng(seed)
    rows = []
    for fy, g in ev.groupby("fy"):
        H = hist.window(fy, w)
        dsub = dir_act.loc[fy - w:fy - 1].groupby(level=["dirAbbr", "inst_id"]).sum()
        act_t = set(a.loc[a["fy"] == fy, "inst_id"])
        pools = {}
        for sid, mem, dr in zip(g["project_id"], g["members"], g["dir"]):
            if dr not in pools:
                if dr in dsub.index.get_level_values(0):
                    pool = dsub.loc[dr]
                    if funded_only:
                        pool = pool[pool.index.isin(act_t)]
                    pw = pool.values.astype(float) / pool.values.sum()
                    pools[dr] = (pool.index.values, pw, dict(zip(pool.index.values, np.log(pw))))
                else:
                    pools[dr] = None
            P = pools[dr]
            k = len(mem)
            if P is None or len(P[0]) < k or any(m not in P[2] for m in mem):
                continue
            ids, pw, lp = P
            ctrls = [C.draw_set(ids, pw, k, rng) for _ in range(k_ctrl)]
            rows.append(dict(stratum=sid, fy=fy, y=1, off=-sum(lp[m] for m in mem), **feats(list(mem), H, attr)))
            for s in ctrls:
                rows.append(dict(stratum=sid, fy=fy, y=0, off=-sum(lp[m] for m in s), **feats(list(s), H, attr)))
    d = pd.DataFrame(rows)
    X = ["subrep", "act", "same_tier", "has_R1", "share_epscor", "share_msi"]
    for yr in [25, 26]:
        for c in X:
            d[f"p{yr}_{c}"] = (d["fy"] == 2000 + yr) * d[c]
    cols = X + [f"p{yr}_{c}" for yr in [25, 26] for c in X]
    return d, cols


def part_b(L, draws=3, nboot=200):
    a, attr, proj = load()
    a = a[a["fy"].between(2011, 2026)].copy()
    hist = History(a, proj)
    est, var, boot_rows = [], [], []
    for dr in range(draws):
        d, cols = build_draw(a, attr, proj, hist, C.SEED + dr)
        y, X, s, off = d["y"].values, d[cols].values, d["stratum"].values, d["off"].values
        b, V, ok = B.clogit(y, X, s, off)
        est.append(b)
        var.append(np.diag(V))
        if dr == 0:
            # stratum bootstrap
            _, sidx = np.unique(s, return_inverse=True)
            groups = pd.Series(np.arange(len(s))).groupby(sidx).apply(np.array).values
            rng = np.random.default_rng(99)
            bs = []
            for r in range(nboot):
                pick = rng.integers(0, len(groups), len(groups))
                idx = np.concatenate([groups[g] for g in pick])
                newstr = np.repeat(np.arange(len(pick)), [len(groups[g]) for g in pick])
                bb, _, _ = B.clogit(y[idx], X[idx], newstr, off[idx])
                bs.append(bb)
                if r % 50 == 0:
                    log(L, f"B bootstrap {r}")
            bs = np.array(bs)
            i25, i26 = cols.index("p25_subrep"), cols.index("p26_subrep")
            for j, c in enumerate(cols + ["diff_p26_p25_subrep"]):
                vals = bs[:, j] if j < len(cols) else bs[:, i26] - bs[:, i25]
                pt = b[j] if j < len(cols) else b[i26] - b[i25]
                boot_rows.append(dict(term=c, coef_draw0=pt, se_boot=vals.std(ddof=1),
                                      ci_lo=np.percentile(vals, 2.5), ci_hi=np.percentile(vals, 97.5),
                                      p_boot=2 * stats.norm.sf(abs(pt / vals.std(ddof=1)))))
    est, var = np.array(est), np.array(var)
    qbar = est.mean(0)
    W = var.mean(0)
    Bv = est.var(0, ddof=1)
    T = W + (1 + 1 / draws) * Bv
    pooled = pd.DataFrame(dict(term=cols, coef=qbar, se_within=np.sqrt(W), se_between=np.sqrt(Bv),
                               se_total=np.sqrt(T), p=2 * stats.norm.sf(np.abs(qbar / np.sqrt(T))),
                               coef_min=est.min(0), coef_max=est.max(0)))
    Bt = pd.DataFrame(boot_rows)
    M = pooled.merge(Bt, on="term", how="outer")
    M.to_csv(os.path.join(RES, "B_rhem_pooled_boot.csv"), index=False)
    log(L, "\nB hyperevent model: pooled across draws (Rubin) and stratum bootstrap (draw 0):")
    log(L, M.round(4).to_string(index=False))


def part_p(L, draws=3):
    """Controls drawn only from institutions that received an award in the event year."""
    a, attr, proj = load()
    a = a[a["fy"].between(2011, 2026)].copy()
    hist = History(a, proj)
    out = []
    for dr in range(draws):
        d, cols = build_draw(a, attr, proj, hist, C.SEED + 100 + dr, funded_only=True)
        wv = d.groupby("stratum")[cols].transform(lambda v: v - v.mean()).abs().sum()
        cc = [c for c in cols if wv[c] > 1e-9]
        b, V, ok = B.clogit(d["y"].values, d[cc].values, d["stratum"].values, d["off"].values)
        se = np.sqrt(np.diag(V))
        for j, c in enumerate(cc):
            out.append(dict(draw=dr, term=c, coef=b[j], se=se[j]))
        log(L, f"P draw {dr}: strata {d['stratum'].nunique()}")
    O = pd.DataFrame(out)
    S = O.groupby("term").agg(coef=("coef", "mean"), se=("se", "mean"), cmin=("coef", "min"), cmax=("coef", "max")).reset_index()
    S["p"] = 2 * stats.norm.sf(np.abs(S["coef"] / S["se"]))
    S.to_csv(os.path.join(RES, "P_rhem_funded_pool.csv"), index=False)
    log(L, "\nP hyperevent model, controls from institutions funded in the event year:")
    log(L, S.round(4).to_string(index=False))


def main():
    parts = sys.argv[1].split(",") if len(sys.argv) > 1 else ["n", "b"]
    for p, fn in [("n", part_n), ("b", part_b), ("p", part_p)]:
        if p in parts:
            L = []
            fn(L)
            with open(os.path.join(RES, f"summary_{p}5.txt"), "w") as f:
                f.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
