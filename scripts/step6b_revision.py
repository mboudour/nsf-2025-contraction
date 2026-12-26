#!/usr/bin/env python3
"""Step 6b. Additional analyses requested in the second round of review.

H  Volume benchmarks: directorate Poisson (main), directorate multinomial,
   division and programme Poisson, project-level Monte Carlo that keeps
   collaborative bundles; rolling (base t-4..t-1) and frozen (base 2021-2024,
   horizons 1 and 2, with historical analogues); calibration by prior award
   frequency; programmes without FY2026 awards removed; stress test that thins
   historical years to FY2026 severity.
I  Re-entry against the volume benchmark.
J  Frozen-network persistence models: networks and controls measured on
   five-year base windows ending in b, outcomes in b+1 and b+2; contraction
   rows use the window FY2020-2024; recurring and non-recurring partners,
   partner concentration; year-specific slopes; severity interaction;
   outcome split by route (prior partner vs other); academic-only; logit
   with average marginal effects (non-R1); state-clustered errors.
K  Wald contrasts FY2026 - FY2025 (rolling LPM, frozen LPM, PPML, RHEM).
L  Year-specific strong-tie slopes in the rolling design (placebo profile).
M  PPML: EPSCoR event study, state-clustered errors, FY2026 exposure terms.
N  Concentration: top-50 overlap and mobility, standard grants only,
   awards below the 99th percentile, obligated amounts.
O  Hyperevent model with the sampling correction for activity-weighted
   controls, eligible groups only, five control draws.
P  Collaborative participation by tier, cross-tier project counts.
Q  Minority-serving institutions: unadjusted and adjusted contrasts.
R  Sample construction counts; fitted LPM values outside [0,1] by tier/year.
"""
import itertools
import os
import random
import sys
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import optimize, stats

sys.path.insert(0, os.path.dirname(__file__))
from nsf_core import ACAD, TIERS, History, lincom, load  # noqa: E402
from step6_analysis import (exposures, feats, inst_years, its, panel, tidy_fx)  # noqa: E402
import pyfixest as pf  # noqa: E402

RES = os.path.join("data", "results2")
SEED = 20261224
GROUPS = [("academic", ACAD), ("R2", ["R2"]), ("other academic", ["other academic"]),
          ("non-academic", ["non-academic"])]


def W(name):
    return os.path.join(RES, name)


def log(L, *x):
    s = " ".join(str(v) for v in x)
    print(s, flush=True)
    L.append(s)


# ======================================================================= H
def unit_col(a, level):
    if level == "prog":
        return a["fundProgramName"].fillna("NA").str.split(",").str[0].str.strip()
    return a[level].fillna("NA")


def poisson_p(a, base_years, t, level="dirAbbr"):
    """P(>=1 award in t) for institutions active in base years."""
    nb = len(base_years)
    base = a[a["fy"].isin(base_years)]
    tgt = a[a["fy"] == t]
    ub, ut = unit_col(base, level), unit_col(tgt, level)
    lam = base.groupby([base["inst_id"], ub]).size() / nb
    nat_b = ub.value_counts() / nb
    nat_t = ut.value_counts()
    q = nat_t.reindex(nat_b.index).fillna(0) / nat_b
    mu = (lam * q.reindex(lam.index.get_level_values(1)).values).groupby(level=0).sum()
    if level != "dirAbbr":
        # awards in units without base presence: spread over the directorate
        new = tgt[~ut.isin(nat_b.index)]
        if len(new):
            lam_d = base.groupby(["inst_id", "dirAbbr"]).size() / nb
            nat_bd = base.groupby("dirAbbr").size() / nb
            r = (new.groupby("dirAbbr").size().reindex(nat_bd.index).fillna(0) / nat_bd)
            mu_d = (lam_d * r.reindex(lam_d.index.get_level_values(1)).values).groupby(level=0).sum()
            mu = mu.add(mu_d, fill_value=0)
    return 1 - np.exp(-mu)


def multinomial_p(a, base_years, t):
    base = a[a["fy"].isin(base_years)]
    n_id = base.groupby(["inst_id", "dirAbbr"]).size()
    N_d = base.groupby("dirAbbr").size()
    p_id = n_id / N_d.reindex(n_id.index.get_level_values(1)).values
    N_t = a[a["fy"] == t].groupby("dirAbbr").size()
    lq = np.log1p(-p_id.clip(upper=1 - 1e-12)) * N_t.reindex(p_id.index.get_level_values(1)).fillna(0).values
    return 1 - np.exp(lq.groupby(level=0).sum())


def project_mc(a, proj_aw, base_years, t, reps, rng):
    """Draw, in each directorate, as many projects as it funded in t from its
    base-year projects (with replacement); institutions in a drawn project
    are funded. Returns the expected funded indicator per institution."""
    base = proj_aw[proj_aw["fy"].isin(base_years)]
    tgt_n = proj_aw[proj_aw["fy"] == t].groupby("dir").size()
    risk = set(a.loc[a["fy"].isin(base_years), "inst_id"])
    hits = Counter()
    pools = {d: list(g["members"]) for d, g in base.groupby("dir")}
    for _ in range(reps):
        funded = set()
        for d, m in tgt_n.items():
            pool = pools.get(d)
            if not pool:
                continue
            idx = rng.integers(0, len(pool), size=int(m))
            for j in idx:
                funded |= pool[j]
        for i in funded & risk:
            hits[i] += 1
    return pd.Series({i: hits.get(i, 0) / reps for i in risk})


def tally(P, act_t, attr, year, bench, extra=None):
    rows = []
    df = pd.DataFrame({"p": P})
    df["obs"] = [int(i in act_t) for i in df.index]
    df["tier"] = [attr["tier"].get(i, "non-academic") for i in df.index]
    for g, keep in GROUPS:
        s = df[df["tier"].isin(keep)]
        rows.append(dict(fy=year, group=g, bench=bench, n=len(s), obs=int(s["obs"].sum()),
                         exp=float(s["p"].sum()), **(extra or {})))
    return rows


def compare(df, keys, pre_mask_col="fy", pre_max=2024, targets=(2025, 2026)):
    out = []
    for k, d in df.groupby(keys):
        d = d.copy()
        d["lr"] = np.log(d["obs"] / d["exp"])
        pre = d[d[pre_mask_col] <= pre_max]["lr"]
        n = len(pre)
        for t in targets:
            r = d[d[pre_mask_col] == t]
            if r.empty or n < 3:
                continue
            r = r.iloc[0]
            z = (r["lr"] - pre.mean()) / pre.std(ddof=1)
            tp = z / np.sqrt(1 + 1 / n)
            ec = r["exp"] * np.exp(pre.mean())
            out.append(dict(zip(keys if isinstance(keys, list) else [keys], k if isinstance(k, tuple) else (k,)),
                            year=t, obs=int(r["obs"]), exp_raw=r["exp"], exp_cal=ec,
                            excess=(r["obs"] - ec) / ec, z=z, df=n - 1, p_t=2 * stats.t.sf(abs(tp), n - 1),
                            p_rank=(1 + (np.abs(pre - pre.mean()) >= abs(r["lr"] - pre.mean())).sum()) / (1 + n),
                            n_pre=n))
    return pd.DataFrame(out)


def part_h(a, attr, proj, L):
    act = {fy: set(g["inst_id"]) for fy, g in a.groupby("fy")}
    rng = np.random.default_rng(SEED)
    # project table at award level: project dir and member set
    proj_aw = proj[["project_id", "fy", "dir", "members"]].copy()
    rows = []
    for t in range(2015, 2027):
        by = list(range(t - 4, t))
        rows += tally(poisson_p(a, by, t, "dirAbbr"), act[t], attr, t, "dir_poisson", {"design": "rolling"})
        rows += tally(multinomial_p(a, by, t), act[t], attr, t, "dir_multinomial", {"design": "rolling"})
        rows += tally(poisson_p(a, by, t, "divAbbr"), act[t], attr, t, "div_poisson", {"design": "rolling"})
        rows += tally(poisson_p(a, by, t, "prog"), act[t], attr, t, "prog_poisson", {"design": "rolling"})
        rows += tally(project_mc(a, proj_aw, by, t, 100, rng), act[t], attr, t, "project_mc", {"design": "rolling"})
    # frozen: base b-3..b, target b+h
    for h in [1, 2]:
        for b in range(2014, 2025):
            t = b + h
            if t > 2026 or (b < 2024 and t > 2024):
                continue
            by = list(range(b - 3, b + 1))
            for bench, P in [("dir_poisson", poisson_p(a, by, t, "dirAbbr")),
                             ("prog_poisson", poisson_p(a, by, t, "prog")),
                             ("project_mc", project_mc(a, proj_aw, by, t, 100, rng))]:
                rows += tally(P, act[t], attr, t, bench, {"design": f"frozen_h{h}"})
    H = pd.DataFrame(rows)
    H.to_csv(W("H_benchmarks_by_fy.csv"), index=False)
    C = compare(H, ["design", "bench", "group"])
    C.to_csv(W("H_benchmarks_compare.csv"), index=False)
    log(L, "\nH benchmark comparison (other academic, R2, academic):")
    log(L, C[C["group"].isin(["other academic", "R2", "academic"])].round(4).to_string(index=False))

    # calibration by prior award frequency (rolling, directorate Poisson)
    fr = []
    for t in range(2015, 2027):
        by = list(range(t - 4, t))
        P = poisson_p(a, by, t)
        nb = a[a["fy"].isin(by)].groupby("inst_id").size()
        df = pd.DataFrame({"p": P, "nb": nb.reindex(P.index).fillna(0)})
        df["obs"] = [int(i in act[t]) for i in df.index]
        df["tier"] = [attr["tier"].get(i, "non-academic") for i in df.index]
        df = df[df["tier"].isin(["R2", "other academic"])]
        df["freq"] = pd.cut(df["nb"], [0, 1, 3, 9, 1e9], labels=["1", "2-3", "4-9", "10+"])
        for f, s in df.groupby("freq", observed=True):
            fr.append(dict(fy=t, freq=str(f), n=len(s), obs=int(s["obs"].sum()), exp=float(s["p"].sum())))
    F = pd.DataFrame(fr)
    FC = compare(F, ["freq"])
    F.to_csv(W("H_by_frequency.csv"), index=False)
    FC.to_csv(W("H_by_frequency_compare.csv"), index=False)
    log(L, "\nH by prior award frequency (R2 + other academic, rolling directorate benchmark):")
    log(L, F.assign(ratio=F["obs"] / F["exp"]).pivot(index="fy", columns="freq", values="ratio").round(3).to_string())
    log(L, FC.round(4).to_string(index=False))

    # programmes without FY2026 awards removed
    fp = unit_col(a, "prog")
    g = a.assign(fp=fp).groupby(["fp", "fy"]).size().unstack(fill_value=0)
    pre = g.loc[:, 2021:2024].mean(axis=1)
    closed = set(g.index[(pre >= 5) & (g.get(2026, 0) == 0)])
    a2 = a[~fp.isin(closed)]
    act2 = {fy: set(x["inst_id"]) for fy, x in a2.groupby("fy")}
    rows = []
    for t in range(2015, 2027):
        rows += tally(poisson_p(a2, list(range(t - 4, t)), t), act2[t], attr, t, "dir_poisson_noclosed")
    X = pd.DataFrame(rows)
    XC = compare(X, ["group"])
    XC.to_csv(W("H_noclosed_compare.csv"), index=False)
    log(L, f"\nH programmes with >=5 awards/yr in 2021-24 and none in FY2026: {len(closed)} "
           f"({int(fp.isin(closed).sum())} awards) removed:")
    log(L, XC.round(4).to_string(index=False))
    pd.Series(sorted(closed)).to_csv(W("H_closed_programmes.csv"), index=False, header=["programme"])

    # stress test: thin historical years to FY2026 severity (project bundles)
    q26 = (a[a["fy"] == 2026].groupby("dirAbbr").size() /
           (a[a["fy"].between(2022, 2025)].groupby("dirAbbr").size() / 4))
    st = []
    pa = a.merge(proj[["project_id", "dir"]], on="project_id", how="left")
    for t in range(2016, 2025):
        by = list(range(t - 4, t))
        base = a[a["fy"].isin(by)]
        lam = base.groupby(["inst_id", "dirAbbr"]).size() / 4
        nat_b = base.groupby("dirAbbr").size() / 4
        yt = pa[pa["fy"] == t]
        for rep in range(30):
            keep = []
            for d, gd in yt.groupby("dir"):
                ps = gd["project_id"].unique()
                k = int(round(min(q26.get(d, 1.0), 1.0) * len(ps)))
                keep.extend(rng.choice(ps, size=k, replace=False))
            th = yt[yt["project_id"].isin(set(keep))]
            nat_t = th.groupby("dirAbbr").size()
            q = nat_t.reindex(nat_b.index).fillna(0) / nat_b
            mu = (lam * q.reindex(lam.index.get_level_values(1)).values).groupby(level=0).sum()
            P = 1 - np.exp(-mu)
            obs = set(th["inst_id"])
            tiers = pd.Series({i: attr["tier"].get(i, "non-academic") for i in P.index})
            for gname, keepg in GROUPS[:3]:
                ids = tiers.index[tiers.isin(keepg)]
                st.append(dict(fy=t, rep=rep, group=gname, obs=sum(i in obs for i in ids),
                               exp=float(P[ids].sum()), awards_kept=len(th), awards_actual=len(yt)))
    S = pd.DataFrame(st)
    S["ratio"] = S["obs"] / S["exp"]
    S.to_csv(W("H_stress_test.csv"), index=False)
    hb = H[(H["design"] == "rolling") & (H["bench"] == "dir_poisson") & H["fy"].between(2016, 2024)].copy()
    hb["ratio_actual"] = hb["obs"] / hb["exp"]
    sm_ = S.groupby(["group", "fy"])["ratio"].mean().rename("ratio_thinned").reset_index().merge(
        hb[["group", "fy", "ratio_actual"]], on=["group", "fy"])
    log(L, "\nH stress test: observed/expected at actual volume and after thinning to FY2026 severity:")
    log(L, sm_.round(4).to_string(index=False))
    log(L, sm_.groupby("group")[["ratio_actual", "ratio_thinned"]].mean().round(4).to_string())
    sm_.to_csv(W("H_stress_summary.csv"), index=False)
    return H


# ======================================================================= I
def part_i(a, attr, L):
    act = {fy: set(g["inst_id"]) for fy, g in a.groupby("fy")}
    rows = []
    for t in range(2015, 2027):
        P = poisson_p(a, list(range(t - 4, t)), t)
        R = [i for i in act[t - 2] - act[t - 1] if i in P.index]
        for g, keep in GROUPS:
            ids = [i for i in R if attr["tier"].get(i, "non-academic") in keep]
            rows.append(dict(fy=t, group=g, n=len(ids), obs=sum(i in act[t] for i in ids),
                             exp=float(P[ids].sum()) if ids else np.nan))
    D = pd.DataFrame(rows)
    D.to_csv(W("I_reentry_benchmark.csv"), index=False)
    C = compare(D[D["n"] > 0], ["group"])
    C.to_csv(W("I_reentry_compare.csv"), index=False)
    log(L, "\nI re-entry against the volume benchmark:")
    log(L, D.assign(ratio=D["obs"] / D["exp"]).pivot(index="fy", columns="group", values="ratio").round(3).to_string())
    log(L, C.round(4).to_string(index=False))


# ======================================================================= J
def frozen_rows(a, attr, hist, proj, b, t, w=5):
    """Institutions active in b-w+1..b; features from that window; outcome in t."""
    H = hist.window(b + 1, w)
    act_t = set(a.loc[a["fy"] == t, "inst_id"])
    by4 = list(range(b - 3, b + 1))
    P = poisson_p(a, by4, t)
    base = a[a["fy"].isin(by4)]
    sh = base.groupby(["inst_id", "dirAbbr"]).size()
    sh = sh / sh.groupby(level=0).transform("sum")
    nat_b = base.groupby("dirAbbr").size() / 4
    q = a[a["fy"] == t].groupby("dirAbbr").size().reindex(nat_b.index).fillna(0) / nat_b
    sev = 1 - (sh * q.reindex(sh.index.get_level_values(1)).values).groupby(level=0).sum()
    shw = sh.unstack(fill_value=0)
    # partner counts per institution and maximum pair count
    maxpair, prior = Counter(), defaultdict(set)
    for pr, c in H["pairs"].items():
        x, y = tuple(pr)
        prior[x].add(y)
        prior[y].add(x)
        maxpair[x] = max(maxpair[x], c)
        maxpair[y] = max(maxpair[y], c)
    # routes in t: awards through a project that includes a prior partner
    pt = proj[(proj["k"] >= 2)]
    via_prior, any_collab = set(), set()
    aw_t = a[a["fy"] == t][["inst_id", "project_id"]]
    mem = dict(zip(pt["project_id"], pt["members"]))
    for i, pid in zip(aw_t["inst_id"], aw_t["project_id"]):
        m = mem.get(pid)
        if m is None:
            continue
        any_collab.add(i)
        if prior.get(i) and (m - {i}) & prior[i]:
            via_prior.add(i)
    rows = []
    for i, n in H["aw"].items():
        tr = attr["tier"].get(i, "non-academic")
        ns, nd = H["strong"].get(i, 0), H["distinct"].get(i, 0)
        ncol = H["collab"].get(i, 0)
        rows.append(dict(
            inst_id=i, base=b, fy=t, h=t - b, funded=int(i in act_t),
            funded_prior=int(i in via_prior), funded_other=int(i in act_t and i not in via_prior),
            lprior=np.log1p(n), lstrong=np.log1p(ns), ldistinct=np.log1p(nd), lnonrec=np.log1p(nd - ns),
            n_strong=ns, n_nonrec=nd - ns, collab_share=ncol / n, years_funded=H["years"][i],
            recency=b + 1 - H["last"][i], ndiv=len(H["divs"][i]),
            conc=maxpair.get(i, 0) / ncol if ncol else 0.0, pexp=float(P.get(i, 0.0)),
            sev=float(sev.get(i, np.nan)), tier=tr, R2=int(tr == "R2"), OTH=int(tr == "other academic"),
            NONAC=int(tr == "non-academic"), epscor=int(bool(attr["epscor"].get(i, False))),
            msi=int(bool(attr["msi_any"].get(i, False))),
            **{f"sh_{d}": float(shw.loc[i, d]) if (i in shw.index and d in shw.columns) else 0.0
               for d in ["BIO", "CISE", "EDU", "ENG", "GEO", "MPS", "SBE", "TIP"]}))
    return rows


def design_frozen(a, attr, hist, proj):
    rows = []
    for h in [1, 2]:
        for b in range(2015, 2025):
            t = b + h
            if t > 2026 or (b < 2024 and t > 2024):
                continue
            rows += frozen_rows(a, attr, hist, proj, b, t)
    d = pd.DataFrame(rows)
    d["c25"] = ((d["fy"] == 2025) & (d["base"] == 2024)).astype(int)
    d["c26"] = ((d["fy"] == 2026) & (d["base"] == 2024)).astype(int)
    for k in range(2, 6):
        d[f"yrs{k}"] = (d["years_funded"] == k).astype(int)
        d[f"rec{k}"] = (d["recency"] == k).astype(int)
    d["lprior2"], d["lprior3"] = d["lprior"] ** 2, d["lprior"] ** 3
    d["h2"] = (d["h"] == 2).astype(int)
    d["fy_h"] = d["fy"].astype(str) + "_" + d["h"].astype(str)
    return d


FLEX = (["lprior", "lprior2", "lprior3", "pexp", "collab_share", "ndiv"] + [f"yrs{k}" for k in range(2, 6)] +
        [f"rec{k}" for k in range(2, 6)] + [f"sh_{x}" for x in ["BIO", "CISE", "EDU", "ENG", "GEO", "MPS", "SBE"]])
TIERX = ["R2", "OTH", "NONAC", "epscor", "msi"]


def fit_lpm(d, y, X, inter, post, fe, cl="inst_id", label=""):
    q = d.copy()
    rhs = list(X)
    for p in post:
        for c in inter:
            q[f"{p}_{c}"] = q[p] * q[c]
            rhs.append(f"{p}_{c}")
    # horizon-specific slopes of the network terms in the frozen design
    if "h2" in q.columns and "fy_h" in fe:
        for c in [x for x in inter if x in ("lstrong", "ldistinct", "lnonrec", "conc")]:
            q[f"h2_{c}"] = q["h2"] * q[c]
            rhs.append(f"h2_{c}")
    if cl == "state":
        q = q.merge(STATE, left_on="inst_id", right_index=True, how="left")
        q["state"] = q["state"].fillna("NA")
    fit = pf.feols(f"{y} ~ {' + '.join(rhs)} | {fe}", data=q, vcov={"CRV1": cl})
    coef = fit.coef()
    cov = pd.DataFrame(fit._vcov, index=coef.index, columns=coef.index)
    td = tidy_fx(fit, label, y)
    return fit, coef, cov, td


def contrasts(coef, cov, label, terms, p1="c25", p2="c26"):
    out = []
    for c in terms:
        n1, n2 = f"{p1}_{c}", f"{p2}_{c}"
        if n1 not in coef.index or n2 not in coef.index:
            continue
        v = np.zeros(len(coef))
        v[list(coef.index).index(n2)] = 1
        v[list(coef.index).index(n1)] = -1
        e = float(v @ coef.values)
        s = float(np.sqrt(v @ cov.values @ v))
        net = []
        for p in [n1, n2]:
            if c in coef.index:
                names = [c, p] + ([f"h2_{c}"] if (p == n2 and f"h2_{c}" in coef.index) else [])
                ee, ss = lincom(coef, cov, names)
            else:
                ee, ss = np.nan, np.nan
            net += [ee, ss]
        out.append(dict(model=label, term=c, b25=coef[n1], se25=np.sqrt(cov.loc[n1, n1]), b26=coef[n2],
                        se26=np.sqrt(cov.loc[n2, n2]), diff=e, se_diff=s, p_diff=2 * stats.norm.sf(abs(e / s)),
                        net25=net[0], se_net25=net[1], net26=net[2], se_net26=net[3]))
    return out


def part_j(a, attr, hist, proj, L):
    d = design_frozen(a, attr, hist, proj)
    d.to_parquet(W("J_frozen_rows.parquet"), index=False)
    log(L, f"\nJ frozen design: {len(d)} rows; contraction rows FY2025 {int(d.c25.sum())}, FY2026 {int(d.c26.sum())}")
    res, con = [], []
    net = ["lstrong", "ldistinct"]
    inter = net + ["pexp", "lprior"] + TIERX
    specs = [("J1_frozen", d, "funded", FLEX + net + TIERX, inter, "fy_h", "inst_id"),
             ("J2_frozen_instFE", d, "funded", FLEX + net + TIERX, inter, "inst_id + fy_h", "inst_id"),
             ("J3_frozen_nonR1", d[d["tier"] != "R1"], "funded", FLEX + net + TIERX, inter, "fy_h", "inst_id"),
             ("J4_frozen_academic", d[d["tier"].isin(ACAD)], "funded", FLEX + net + TIERX, inter, "fy_h", "inst_id"),
             ("J5_recurring_nonrec", d, "funded", FLEX + ["lstrong", "lnonrec", "conc"] + TIERX,
              ["lstrong", "lnonrec", "conc", "pexp", "lprior"] + TIERX, "fy_h", "inst_id"),
             ("J6_route_prior", d, "funded_prior", FLEX + net + TIERX, inter, "fy_h", "inst_id"),
             ("J7_route_other", d, "funded_other", FLEX + net + TIERX, inter, "fy_h", "inst_id"),
             ("J8_state_cluster", d, "funded", FLEX + net + TIERX, inter, "fy_h", "state")]
    fits = {}
    for lab, dd, y, X, it, fe, cl in specs:
        fit, coef, cov, td = fit_lpm(dd, y, X, it, ["c25", "c26"], fe, cl=cl, label=lab)
        res.append(td)
        con += contrasts(coef, cov, lab, [c for c in it if c not in ("pexp", "lprior")])
        fits[lab] = (coef, cov, fit)
    R = pd.concat(res, ignore_index=True)
    R.to_csv(W("J_frozen_lpm.csv"), index=False)
    Cn = pd.DataFrame(con)
    Cn.to_csv(W("J_frozen_contrasts.csv"), index=False)
    log(L, "\nJ frozen models: FY2025 and FY2026 interactions, net slopes and FY2026-FY2025 contrasts:")
    log(L, Cn.round(4).to_string(index=False))

    # predicted-probability contrasts: 1 vs 3 recurring partners (J5 coefficients)
    coef, cov, _ = fits["J5_recurring_nonrec"]
    dl = np.log(4) - np.log(2)
    pp = []
    for lab, names in [("historical (h=2)", ["lstrong", "h2_lstrong"]), ("FY2025", ["lstrong", "c25_lstrong"]),
                       ("FY2026", ["lstrong", "h2_lstrong", "c26_lstrong"])]:
        e, s = lincom(coef, cov, [n for n in names if n in coef.index])
        pp.append(dict(period=lab, diff_3_vs_1=e * dl, se=s * dl))
    PP = pd.DataFrame(pp)
    PP.to_csv(W("J_pred_contrast.csv"), index=False)
    log(L, "\nJ predicted difference in P(new award), 3 vs 1 recurring partners (J5):")
    log(L, PP.round(4).to_string(index=False))

    # year-specific slopes (frozen), by horizon
    ys = []
    for h in [1, 2]:
        dh = d[d["h"] == h].copy()
        cols = []
        for t in sorted(dh["fy"].unique()):
            c = f"s{t}"
            dh[c] = (dh["fy"] == t) * dh["lstrong"]
            cols.append(c)
        fit = pf.feols(f"funded ~ {' + '.join(FLEX + ['ldistinct'] + TIERX + cols)} | fy", data=dh,
                       vcov={"CRV1": "inst_id"})
        tdd = fit.tidy()
        for c in cols:
            ys.append(dict(design="frozen", h=h, fy=int(c[1:]), est=tdd.loc[c, "Estimate"], se=tdd.loc[c, "Std. Error"]))
    Y = pd.DataFrame(ys)

    # severity interaction (all rows)
    q = d.copy()
    q["sev_strong"] = q["sev"] * q["lstrong"]
    q["sev_dist"] = q["sev"] * q["ldistinct"]
    q["sev_c"] = q["sev"]
    sv = []
    for lab, dd in [("all", q), ("nonR1", q[q["tier"] != "R1"]), ("pre2025_only", q[q["fy"] <= 2024])]:
        fit = pf.feols(f"funded ~ {' + '.join(FLEX + ['lstrong', 'ldistinct'] + TIERX + ['sev_c', 'sev_strong', 'sev_dist'])} | fy_h",
                       data=dd, vcov={"CRV1": "inst_id"})
        tdd = fit.tidy()
        for c in ["sev_c", "sev_strong", "sev_dist"]:
            sv.append(dict(sample=lab, term=c, est=tdd.loc[c, "Estimate"], se=tdd.loc[c, "Std. Error"],
                           p=tdd.loc[c, "Pr(>|t|)"], nobs=fit._N))
    SV = pd.DataFrame(sv)
    SV.to_csv(W("J_severity.csv"), index=False)
    log(L, "\nJ severity interaction (severity = 1 - portfolio-weighted directorate volume factor):")
    log(L, SV.round(4).to_string(index=False))
    log(L, "severity distribution, contraction rows:",
        d.loc[d.c26 == 1, "sev"].describe().round(3).to_dict(), d.loc[d.c25 == 1, "sev"].describe().round(3).to_dict(),
        "historical:", d.loc[d.fy <= 2024, "sev"].describe().round(3).to_dict())

    # logit, non-R1, average marginal effects
    nl = d[d["tier"] != "R1"].copy()
    for p in ["c25", "c26"]:
        for c in ["lstrong", "ldistinct"]:
            nl[f"{p}_{c}"] = nl[p] * nl[c]
    nl["h2_lstrong"] = nl["h2"] * nl["lstrong"]
    nl["h2_ldistinct"] = nl["h2"] * nl["ldistinct"]
    Xl = FLEX + ["lstrong", "ldistinct", "h2_lstrong", "h2_ldistinct"] + TIERX + \
        ["c25_lstrong", "c26_lstrong", "c25_ldistinct", "c26_ldistinct"]
    Xl = [x for x in Xl if x != "R1"]
    fyd = pd.get_dummies(nl["fy_h"], prefix="fh", drop_first=True, dtype=float)
    Xm = sm.add_constant(pd.concat([nl[Xl].astype(float), fyd], axis=1))
    lg = sm.Logit(nl["funded"].astype(float), Xm).fit(disp=0, maxiter=200, cov_type="cluster",
                                                       cov_kwds={"groups": pd.factorize(nl["inst_id"])[0]})
    pr = lg.predict(Xm)
    ame = []
    for lab, mask, names in [("historical h=2", (nl["h"] == 2) & (nl["c26"] == 0) & (nl["fy"] <= 2024), ["lstrong", "h2_lstrong"]),
                             ("FY2025", nl["c25"] == 1, ["lstrong", "c25_lstrong"]),
                             ("FY2026", nl["c26"] == 1, ["lstrong", "h2_lstrong", "c26_lstrong"])]:
        b = sum(lg.params[n] for n in names)
        ame.append(dict(period=lab, ame_lstrong=float((pr[mask] * (1 - pr[mask])).mean() * b), n=int(mask.sum())))
    LG = pd.DataFrame(ame)
    LG["logit_c26_lstrong"] = lg.params["c26_lstrong"]
    LG["logit_c26_lstrong_p"] = lg.pvalues["c26_lstrong"]
    LG["logit_c25_lstrong"] = lg.params["c25_lstrong"]
    LG["logit_c25_lstrong_p"] = lg.pvalues["c25_lstrong"]
    LG.to_csv(W("J_logit_ame.csv"), index=False)
    log(L, "\nJ logit (non-R1), average marginal effect of log strong-tie partners:")
    log(L, LG.round(4).to_string(index=False))
    return d, fits, Y


# ======================================================================= K/L (rolling design)
def part_kl(a, attr, hist, L):
    d = inst_years(a, attr, hist, 5, range(2016, 2027))
    for k in range(2, 6):
        d[f"yrs{k}"] = (d["years_funded"] == k).astype(int)
        d[f"rec{k}"] = (d["recency"] == k).astype(int)
    d["lprior2"], d["lprior3"] = d["lprior"] ** 2, d["lprior"] ** 3
    d = d.rename(columns={"post25": "c25", "post26": "c26"})
    X = FLEX + ["lstrong", "ldistinct"] + TIERX
    inter = ["lstrong", "ldistinct", "pexp", "lprior"] + TIERX
    con, res = [], []
    for lab, dd, fe, cl in [("C2_rolling", d, "fy", "inst_id"), ("C3_rolling_instFE", d, "inst_id + fy", "inst_id"),
                            ("C2_rolling_state", d, "fy", "state")]:
        fit, coef, cov, td = fit_lpm(dd, "funded", X, inter, ["c25", "c26"], fe, cl=cl, label=lab)
        con += contrasts(coef, cov, lab, ["lstrong", "ldistinct"] + TIERX)
        res.append(td)
        if lab == "C2_rolling":
            fv = fit.predict()
            oob = pd.DataFrame({"fy": d["fy"].values, "tier": d["tier"].values,
                                "out": (fv < 0) | (fv > 1), "below": fv < 0, "above": fv > 1})
            ob = oob.groupby("tier")[["out", "below", "above"]].mean()
            log(L, "\nR fitted C2 values outside [0,1] by tier:", ob.round(3).to_string())
            log(L, oob.groupby("fy")["out"].mean().round(3).to_string())
    K = pd.DataFrame(con)
    K.to_csv(W("K_rolling_contrasts.csv"), index=False)
    log(L, "\nK rolling models: interactions, net slopes and FY2026-FY2025 contrasts:")
    log(L, K.round(4).to_string(index=False))
    # year-specific slopes, rolling, C2 controls
    q = d.copy()
    cols = []
    for t in range(2016, 2027):
        q[f"s{t}"] = (q["fy"] == t) * q["lstrong"]
        cols.append(f"s{t}")
    fit = pf.feols(f"funded ~ {' + '.join(FLEX + ['ldistinct'] + TIERX + cols)} | fy", data=q, vcov={"CRV1": "inst_id"})
    tdd = fit.tidy()
    Y = pd.DataFrame([dict(design="rolling", h=0, fy=int(c[1:]), est=tdd.loc[c, "Estimate"],
                           se=tdd.loc[c, "Std. Error"]) for c in cols])
    return Y


# ======================================================================= M
def year_slopes_full(a, attr, hist, proj, L):
    """Year-specific slopes with every interacted control also year-specific."""
    inter = ["lstrong", "ldistinct", "pexp", "lprior"] + TIERX
    out = []
    d = inst_years(a, attr, hist, 5, range(2016, 2027))
    for k in range(2, 6):
        d[f"yrs{k}"] = (d["years_funded"] == k).astype(int)
        d[f"rec{k}"] = (d["recency"] == k).astype(int)
    d["lprior2"], d["lprior3"] = d["lprior"] ** 2, d["lprior"] ** 3
    fr = pd.read_parquet(W("J_frozen_rows.parquet"))
    for design, dd, fe in [("rolling", d, "fy"), ("frozen_h1", fr[fr["h"] == 1], "fy"),
                           ("frozen_h2", fr[fr["h"] == 2], "fy")]:
        for fe_lab, fe2 in [("", fe), ("_instFE", "inst_id + " + fe)]:
            q = dd.copy()
            rhs = [x for x in FLEX if x not in ("pexp", "lprior")]
            for t in sorted(q["fy"].unique()):
                for c in inter:
                    q[f"y{t}_{c}"] = (q["fy"] == t) * q[c]
                    rhs.append(f"y{t}_{c}")
            fit = pf.feols(f"funded ~ {' + '.join(rhs)} | {fe2}", data=q, vcov={"CRV1": "inst_id"})
            td = fit.tidy()
            for t in sorted(q["fy"].unique()):
                for c in ["lstrong", "ldistinct"]:
                    k = f"y{t}_{c}"
                    if k in td.index:
                        out.append(dict(design=design + fe_lab, fy=int(t), term=c, est=td.loc[k, "Estimate"],
                                        se=td.loc[k, "Std. Error"]))
    Y = pd.DataFrame(out)
    Y.to_csv(W("L_year_slopes_full.csv"), index=False)
    z = []
    for (dsg, term), g in Y.groupby(["design", "term"]):
        pre = g[g["fy"] <= 2024]["est"]
        for t in [2025, 2026]:
            r = g[g["fy"] == t]
            if r.empty:
                continue
            e = r["est"].iloc[0]
            zz = (e - pre.mean()) / pre.std(ddof=1)
            z.append(dict(design=dsg, term=term, year=t, est=e, pre_mean=pre.mean(), pre_sd=pre.std(ddof=1),
                          pre_min=pre.min(), pre_max=pre.max(), z=zz, n_pre=len(pre),
                          rank=int((pre >= e).sum())))
    Z = pd.DataFrame(z)
    Z.to_csv(W("L_year_slopes_placebo.csv"), index=False)
    log(L, "\nL year-specific slopes (all interacted controls year-specific):")
    log(L, Y.pivot_table(index="fy", columns=["design", "term"], values="est").round(4).to_string())
    log(L, Z.round(4).to_string(index=False))


def part_m(a, attr, L):
    exp = exposures(a)
    p, _ = panel(a, attr, exp)
    p = p.merge(STATE, left_on="inst_id", right_index=True, how="left")
    p["state"] = p["state"].fillna("NA")
    rhs = " + ".join(f"p{yr}_{c}" for yr in [25, 26] for c in ["R2", "OTH", "msi", "epscor", "z_ps_share",
                                                              "z_term_rate", "z_topic_exp"])
    out, con = [], []
    for y in ["n", "amt"]:
        for lab, cl in [("M3", "inst_id"), ("M3_state", "state")]:
            fit = pf.fepois(f"{y} ~ {rhs} | pair + dir_fy", data=p, vcov={"CRV1": cl})
            coef = fit.coef()
            cov = pd.DataFrame(fit._vcov, index=coef.index, columns=coef.index)
            out.append(tidy_fx(fit, lab, y))
            for c in ["R2", "OTH", "msi", "epscor", "z_ps_share", "z_term_rate", "z_topic_exp"]:
                r = contrasts(coef, cov, f"{lab}_{y}", [c], "p25", "p26")
                con += r
    # EPSCoR event study (with tier-year terms)
    q = p.copy()
    cols = []
    for yr in range(2013, 2027):
        if yr == 2024:
            continue
        for g in ["epscor", "R2", "OTH"]:
            c = f"y{yr}_{g}"
            q[c] = ((q["fy"] == yr) & (q[g] == 1)).astype(int)
            cols.append(c)
    es = []
    for y in ["n", "amt"]:
        fit = pf.fepois(f"{y} ~ {' + '.join(cols)} | pair + dir_fy", data=q, vcov={"CRV1": "state"})
        td = fit.tidy()
        for c in [c for c in cols if c.endswith("_epscor")]:
            es.append(dict(outcome=y, fy=int(c[1:5]), est=td.loc[c, "Estimate"], se=td.loc[c, "Std. Error"],
                           p=td.loc[c, "Pr(>|t|)"]))
    M = pd.concat(out, ignore_index=True)
    M.to_csv(W("M_ppml_state.csv"), index=False)
    MC = pd.DataFrame(con)
    MC.to_csv(W("M_ppml_contrasts.csv"), index=False)
    ES = pd.DataFrame(es)
    ES.to_csv(W("M_epscor_event.csv"), index=False)
    log(L, "\nM PPML M3 with institution and state clusters, FY2026-FY2025 contrasts:")
    log(L, MC.round(4).to_string(index=False))
    log(L, "\nM EPSCoR event study (state clusters, reference FY2024):")
    log(L, ES.round(4).to_string(index=False))


# ======================================================================= N
def part_n(a, attr, L):
    rows = []
    top_pre = a[a["fy"].between(2021, 2024)].groupby("inst_id").size().nlargest(50).index
    top_pre_d = a[a["fy"].between(2021, 2024)].groupby("inst_id")["amt_m"].sum().nlargest(50).index
    p99 = a.loc[a["fy"].between(2013, 2024), "estimatedTotalAmt"].quantile(0.99)
    variants = {
        "all": a,
        "standard_grants": a[a["transType"] == "Standard Grant"],
        "below_p99": a[a["estimatedTotalAmt"].fillna(0) <= p99],
        "no_coop": a[a["transType"] != "Cooperative Agreement"],
    }
    for name, df in variants.items():
        for fy, g in df[df["fy"].between(2013, 2026)].groupby("fy"):
            s_amt = g.groupby("inst_id")["amt_m"].sum()
            s_obl = g.groupby("inst_id")["fundsObligatedAmt"].sum()
            s_amt, s_obl = s_amt / s_amt.sum(), s_obl / s_obl.sum()
            rows.append(dict(variant=name, fy=fy, top50_amt=s_amt.nlargest(50).sum(),
                             top50_obl=s_obl.nlargest(50).sum(),
                             fixed_top50_amt_byn=s_amt.reindex(top_pre).fillna(0).sum(),
                             fixed_top50_amt_byd=s_amt.reindex(top_pre_d).fillna(0).sum()))
    N = pd.DataFrame(rows)
    N.to_csv(W("N_concentration_variants.csv"), index=False)
    it = []
    for (v), d in N.groupby("variant"):
        for c in ["top50_amt", "top50_obl", "fixed_top50_amt_byn", "fixed_top50_amt_byd"]:
            for r in its(d, c):
                it.append(dict(variant=v, **r))
    NI = pd.DataFrame(it)
    NI.to_csv(W("N_concentration_its.csv"), index=False)
    log(L, "\nN concentration variants (ITS):")
    log(L, NI[["variant", "metric", "year", "obs", "pred", "t", "p", "p_placebo"]].round(4).to_string(index=False))
    # overlap and mobility of the top 50 by dollars
    tops = {fy: set(g.groupby("inst_id")["amt_m"].sum().nlargest(50).index) for fy, g in a.groupby("fy")}
    ov = [dict(fy=fy, overlap_prev=len(tops[fy] & tops[fy - 1]), overlap_fixed_d=len(tops[fy] & set(top_pre_d)))
          for fy in range(2014, 2027)]
    OV = pd.DataFrame(ov)
    g26 = a[a["fy"] == 2026].groupby("inst_id")["amt_m"].sum()
    top26 = g26.nlargest(50)
    new26 = [i for i in top26.index if i not in set(top_pre_d)]
    share_new = g26[new26].sum() / g26.sum()
    big = a[a["fy"] == 2026].nlargest(10, "estimatedTotalAmt")[["inst_id", "estimatedTotalAmt", "transType", "dirAbbr"]]
    OV.to_csv(W("N_top50_overlap.csv"), index=False)
    log(L, "\nN top-50 (dollars) overlap with previous year and with the FY2021-24 top 50:", OV.to_string(index=False))
    log(L, f"FY2026 top-50 members not in the FY2021-24 top 50: {len(new26)}; their share of FY2026 dollars {share_new:.4f}")
    log(L, "largest FY2026 awards:", big.to_string(index=False))
    log(L, f"99th percentile of award size FY2013-2024: {p99:,.0f}")


# ======================================================================= O (corrected hyperevent model)
def clogit(y, X, strata, offset):
    """Conditional logit with an offset (one case per stratum), maximized by
    L-BFGS on the exact log likelihood; covariance from the Hessian."""
    X = np.asarray(X, float)
    off = np.asarray(offset, float)
    y = np.asarray(y, int)
    _, sidx = np.unique(strata, return_inverse=True)
    S = sidx.max() + 1

    def nll(beta):
        eta = X @ beta + off
        m = np.full(S, -np.inf)
        np.maximum.at(m, sidx, eta)
        ex = np.exp(eta - m[sidx])
        den = np.bincount(sidx, ex, S)
        lse = m + np.log(den)
        ll = (eta * y).sum() - lse.sum()
        w = ex / den[sidx]
        xbar = np.zeros((S, X.shape[1]))
        np.add.at(xbar, sidx, X * w[:, None])
        g = (X * y[:, None]).sum(0) - xbar.sum(0)
        return -ll, -g

    r = optimize.minimize(nll, np.zeros(X.shape[1]), jac=True, method="L-BFGS-B",
                          options={"maxiter": 2000, "gtol": 1e-7})
    beta = r.x
    eta = X @ beta + off
    m = np.full(S, -np.inf)
    np.maximum.at(m, sidx, eta)
    ex = np.exp(eta - m[sidx])
    w = ex / np.bincount(sidx, ex, S)[sidx]
    xbar = np.zeros((S, X.shape[1]))
    np.add.at(xbar, sidx, X * w[:, None])
    dx = X - xbar[sidx]
    Hm = (dx * w[:, None]).T @ dx
    return beta, np.linalg.pinv(Hm), r.success


def part_o(a, attr, proj, hist, L, w=5, k_ctrl=10, draws=3):
    ev = proj[(proj["k"] >= 2) & proj["fy"].between(2011 + w, 2026)]
    dir_act = a.groupby(["fy", "dirAbbr", "inst_id"]).size()
    X = ["subrep", "act", "same_tier", "has_R1", "share_epscor", "share_msi"]
    allres = []
    elig_stats = []
    for dr_i in range(draws):
        rng = np.random.default_rng(SEED + dr_i)
        rows = []
        n_ev = n_elig = 0
        for fy, g in ev.groupby("fy"):
            H = hist.window(fy, w)
            dsub = dir_act.loc[fy - w:fy - 1].groupby(level=["dirAbbr", "inst_id"]).sum()
            pools = {}
            for sid, mem, dr in zip(g["project_id"], g["members"], g["dir"]):
                n_ev += 1
                if dr not in pools:
                    if dr in dsub.index.get_level_values(0):
                        pool = dsub.loc[dr]
                        pools[dr] = (pool.index.values, pool.values.astype(float) / pool.values.sum(),
                                     dict(zip(pool.index.values, pool.values.astype(float) / pool.values.sum())))
                    else:
                        pools[dr] = None
                P = pools[dr]
                k = len(mem)
                if P is None or len(P[0]) < k or any(m not in P[2] for m in mem):
                    continue
                n_elig += 1
                ids, pw, pdict = P
                # offset: - log of the (approximate) probability of drawing the set
                off_obs = -sum(np.log(pdict[m]) for m in mem)
                rows.append(dict(stratum=sid, fy=fy, y=1, off=off_obs, **feats(mem, H, attr)))
                for _ in range(k_ctrl):
                    s = rng.choice(ids, size=k, replace=False, p=pw)
                    rows.append(dict(stratum=sid, fy=fy, y=0, off=-sum(np.log(pdict[m]) for m in s),
                                     **feats(list(s), H, attr)))
        d = pd.DataFrame(rows)
        if dr_i == 0:
            elig_stats.append(dict(events=n_ev, eligible=n_elig, share=n_elig / n_ev))
        for yr in [25, 26]:
            for c in X:
                d[f"p{yr}_{c}"] = (d["fy"] == 2000 + yr) * d[c]
        cols = X + [f"p{yr}_{c}" for yr in [25, 26] for c in X]
        wv = d.groupby("stratum")[cols].transform(lambda v: v - v.mean()).abs().sum()
        cols = [c for c in cols if wv[c] > 1e-9]
        for corr in ["corrected", "uncorrected"]:
            off = d["off"].values if corr == "corrected" else np.zeros(len(d))
            b, V, ok = clogit(d["y"].values, d[cols].values, d["stratum"].values, off)
            if not ok:
                log(L, f"  clogit did not converge: draw {dr_i}, {corr}")
            se = np.sqrt(np.diag(V))
            i25, i26 = cols.index("p25_subrep"), cols.index("p26_subrep")
            dv = b[i26] - b[i25]
            dse = np.sqrt(V[i26, i26] + V[i25, i25] - 2 * V[i25, i26])
            for j, c in enumerate(cols):
                allres.append(dict(draw=dr_i, model=corr, term=c, coef=b[j], se=se[j],
                                   p=2 * stats.norm.sf(abs(b[j] / se[j]))))
            allres.append(dict(draw=dr_i, model=corr, term="diff_p26_p25_subrep", coef=dv, se=dse,
                               p=2 * stats.norm.sf(abs(dv / dse))))
    O = pd.DataFrame(allres)
    O.to_csv(W("O_rhem_corrected.csv"), index=False)
    summ = O.groupby(["model", "term"]).agg(coef=("coef", "mean"), coef_sd_draws=("coef", "std"),
                                            se=("se", "mean"), p_median=("p", "median")).reset_index()
    summ.to_csv(W("O_rhem_summary.csv"), index=False)
    log(L, "\nO hyperevent model, eligible groups:", elig_stats)
    log(L, summ[summ["term"].str.contains("subrep|act$")].round(4).to_string(index=False))


# ======================================================================= P, Q, R
def part_pqr(a, attr, proj, L):
    t4 = lambda i: attr["tier"].get(i, "non-academic")
    rows = []
    for fy, g in proj[(proj["k"] >= 2) & proj["fy"].between(2013, 2026)].groupby("fy"):
        inst = set().union(*g["members"])
        r = {"fy": fy, "projects": len(g),
             "cross_tier_projects": int(sum(len({t4(i) for i in m}) > 1 for m in g["members"]))}
        for t in TIERS:
            r[f"inst_{t}"] = sum(1 for i in inst if t4(i) == t)
        r["projects_with_other_academic"] = int(sum(any(t4(i) == "other academic" for i in m) for m in g["members"]))
        r["projects_R1_other_academic"] = int(sum(any(t4(i) == "R1" for i in m) and any(t4(i) == "other academic" for i in m)
                                                for m in g["members"]))
        rows.append(r)
    P = pd.DataFrame(rows)
    P.to_csv(W("P_collab_participation.csv"), index=False)
    log(L, "\nP collaborative participation by tier:", P.to_string(index=False))

    d = pd.read_parquet(os.path.join("data", "results", "C_inst_years.parquet"))
    d = d[d["tier"].isin(["R2", "other academic"])].copy()
    at = attr[["hbcu", "tribal", "hsi", "pbi", "nasnti"]]
    d = d.merge(at, left_on="inst_id", right_index=True, how="left")
    out = []
    for g in ["msi", "hbcu", "tribal", "hsi", "pbi"]:
        d[g] = d[g].fillna(False).astype(int)
        q = d.copy()
        q["g25"] = q["post25"] * q[g]
        q["g26"] = q["post26"] * q[g]
        for lab, rhs in [("unadjusted", f"{g} + g25 + g26"),
                         ("adjusted", f"{g} + g25 + g26 + lprior + pexp + OTH + epscor + lstrong")]:
            fit = pf.feols(f"funded ~ {rhs} | fy", data=q, vcov={"CRV1": "inst_id"})
            td = fit.tidy()
            for c in ["g25", "g26"]:
                out.append(dict(group=g, model=lab, term=c, est=td.loc[c, "Estimate"], se=td.loc[c, "Std. Error"],
                                p=td.loc[c, "Pr(>|t|)"], n_group=int(q.drop_duplicates("inst_id")[g].sum())))
    Q = pd.DataFrame(out)
    Q.to_csv(W("Q_msi.csv"), index=False)
    rates = d.groupby(["msi", np.where(d.post25 == 1, "2025", np.where(d.post26 == 1, "2026", "pre"))])["funded"].mean()
    log(L, "\nQ minority-serving contrasts (R2 and other academic, rolling risk set):", Q.round(4).to_string(index=False))
    log(L, "funded rates by MSI status:", rates.round(3).to_string())


def sample_counts(L):
    s3 = open("step3_summary.txt").read().splitlines()[:6]
    log(L, "\nR sample construction (step 3):", *s3)


# ======================================================================= main
def main():
    global STATE
    parts = sys.argv[1].split(",") if len(sys.argv) > 1 else None
    os.makedirs(RES, exist_ok=True)
    L = []
    a, attr, proj = load()
    a = a[a["fy"].between(2011, 2026)].copy()
    STATE = (a.groupby("inst_id")["awardeeStateCode"].agg(lambda s: s.mode().iat[0] if len(s.mode()) else "NA")
             .rename("state").to_frame())
    hist = History(a, proj)
    if parts:
        if "l2" in parts:
            year_slopes_full(a, attr, hist, proj, L)
        if "o" in parts:
            part_o(a, attr, proj, hist, L)
        with open(W("summary_part2.txt"), "w") as f:
            f.write("\n".join(L) + "\n")
        return
    sample_counts(L)
    part_h(a, attr, proj, L)
    part_i(a, attr, L)
    d, fits, Yf = part_j(a, attr, hist, proj, L)
    Yr = part_kl(a, attr, hist, L)
    Y = pd.concat([Yr, Yf], ignore_index=True)
    Y.to_csv(W("L_year_slopes.csv"), index=False)
    log(L, "\nL year-specific strong-tie slopes:", Y.round(4).to_string(index=False))
    part_m(a, attr, L)
    part_n(a, attr, L)
    part_pqr(a, attr, proj, L)
    part_o(a, attr, proj, hist, L)
    with open(W("summary.txt"), "w") as f:
        f.write("\n".join(L) + "\n")


STATE = None

if __name__ == "__main__":
    main()
