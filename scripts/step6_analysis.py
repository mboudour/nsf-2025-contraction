#!/usr/bin/env python3
"""Step 6 (revised). All analyses of the revised paper, FY2013-FY2026.

A  Participation and concentration by FY; fixed populations; rolling risk
   sets; a fixed pre-2025 top-50 group; ITS (trend 2013-2024) for FY2025 and
   FY2026; decomposition of the change in awards.
B  Volume-conditioned benchmark: expected probability that an institution
   receives >= 1 new award in year t if every directorate's award volume
   changes by its observed factor and the institution keeps its recent
   (t-4..t-1) share: P = 1 - exp(-sum_d q_dt * lambda_id). Observed minus
   expected, by tier, compared with the same quantity in 2016-2024.
C  Funding persistence and collaborative embeddedness: linear probability
   models of receiving a new award in t among institutions with an award in
   t-W..t-1; net FY2025/FY2026 slopes with standard errors; flexible
   activity controls; volume-expected probability; institution fixed effects.
D  PPML panel (institution x directorate x FY) with tier, MSI, EPSCoR and
   exposure interactions for FY2025 and FY2026; event study; trend windows.
E  Relational hyperevent model with uniform and directorate-matched,
   activity-weighted controls (SI).
F  Tier mixing of funded collaborations by FY (participant-weighted and
   project-equal), curveball null; share of projects spanning tiers.
G  Re-entry in FY2026 of institutions without a new award in FY2025.

Usage: python scripts/step6_analysis.py [--proc DIR] [--res DIR] [--win 5]
       [--strict] [--no-epscor-prog] [--quick]
"""
import argparse
import itertools
import os
import random
import sys
from collections import Counter

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.discrete.conditional_models import ConditionalLogit

sys.path.insert(0, os.path.dirname(__file__))
from nsf_core import ACAD, TIERS, History, gini, lincom, load  # noqa: E402

import pyfixest as pf  # noqa: E402

Y0, YP, YL = 2013, 2025, 2026      # first analysis year, first post year, last year
SEED = 20251


# ------------------------------------------------------------------ helpers
def its(df, col, targets=(2025, 2026), y0=Y0):
    d = df[df["fy"] >= y0].set_index("fy")[col].astype(float)
    pre = d[d.index < 2025]
    x, y = pre.index.values.astype(float), pre.values
    r = stats.linregress(x, y)
    n = len(x)
    s = np.sqrt(((y - r.intercept - r.slope * x) ** 2).sum() / (n - 2))
    out = {}
    plac = []
    for yr in range(y0 + 4, 2025):
        q = d[d.index < yr]
        xq, yq = q.index.values.astype(float), q.values
        rq = stats.linregress(xq, yq)
        sq = np.sqrt(((yq - rq.intercept - rq.slope * xq) ** 2).sum() / (len(xq) - 2))
        sp = sq * np.sqrt(1 + 1 / len(xq) + (yr - xq.mean()) ** 2 / ((xq - xq.mean()) ** 2).sum())
        plac.append(abs((d[yr] - rq.intercept - rq.slope * yr) / sp))
    plac = np.array(plac)
    for t in targets:
        if t not in d.index:
            continue
        se = s * np.sqrt(1 + 1 / n + (t - x.mean()) ** 2 / ((x - x.mean()) ** 2).sum())
        yhat = r.intercept + r.slope * t
        tv = (d[t] - yhat) / se
        out[t] = dict(metric=col, year=t, obs=d[t], pred=yhat, diff=d[t] - yhat,
                      rel=(d[t] - yhat) / yhat if yhat else np.nan, t=tv,
                      p=2 * stats.t.sf(abs(tv), n - 2), n_placebo=len(plac),
                      p_placebo=(1 + (plac >= abs(tv)).sum()) / (1 + len(plac)))
    return list(out.values())


def tidy_fx(fit, model, outcome):
    td = fit.tidy().reset_index()
    td = td.rename(columns={td.columns[0]: "term"})
    td.insert(0, "model", model)
    td.insert(1, "outcome", outcome)
    td["nobs"] = fit._N
    return td


# ------------------------------------------------------------------ A
def part_a(a, attr):
    rows = []
    top50_pre = (a[a["fy"].between(2021, 2024)].groupby("inst_id").size().nlargest(50).index)
    for fy, g in a[a["fy"].between(Y0, YL)].groupby("fy"):
        by_i = g.groupby("inst_id").agg(n=("id", "size"), amt=("amt_m", "sum"))
        s_amt, s_n = by_i["amt"] / by_i["amt"].sum(), by_i["n"] / by_i["n"].sum()
        tier = attr["tier"].reindex(by_i.index).fillna("non-academic")
        rows.append(dict(
            fy=fy, active_inst=len(by_i), active_acad=int(tier.isin(ACAD).sum()),
            active_R1=int((tier == "R1").sum()), active_R2=int((tier == "R2").sum()),
            active_oth=int((tier == "other academic").sum()), active_nonac=int((tier == "non-academic").sum()),
            awards=int(by_i["n"].sum()), amount_m=by_i["amt"].sum(),
            gini_amt=gini(by_i["amt"]), gini_n=gini(by_i["n"]),
            top10_amt=s_amt.nlargest(10).sum(), top50_amt=s_amt.nlargest(50).sum(),
            top10_n=s_n.nlargest(10).sum(), top50_n=s_n.nlargest(50).sum(),
            fixed_top50_n=s_n.reindex(top50_pre).fillna(0).sum(),
            fixed_top50_amt=s_amt.reindex(top50_pre).fillna(0).sum()))
    m = pd.DataFrame(rows)

    # fixed population: any award FY2013-2024 (all; academic)
    tab = a[a["fy"].between(Y0, YL)].groupby(["inst_id", "fy"]).agg(n=("id", "size"), amt=("amt_m", "sum"))
    pop = a.loc[a["fy"].between(Y0, 2024), "inst_id"].unique()
    acad = [i for i in pop if attr["tier"].get(i, "non-academic") in ACAD]
    fp = []
    for fy in range(Y0, YL + 1):
        g = tab.xs(fy, level="fy") if fy in tab.index.get_level_values("fy") else tab.iloc[:0]
        for lab, P in [("all", pop), ("academic", acad)]:
            n = g["n"].reindex(P).fillna(0)
            am = g["amt"].reindex(P).fillna(0)
            fp.append(dict(fy=fy, pop=lab, size=len(P), funded=int((n > 0).sum()),
                           gini_n=gini(n), gini_amt=gini(am)))
    fp = pd.DataFrame(fp)

    # rolling risk set: academic institutions with an award in t-5..t-1
    rr = []
    act = {fy: set(g["inst_id"]) for fy, g in a.groupby("fy")}
    for t in range(2016, YL + 1):
        risk = set().union(*[act.get(y, set()) for y in range(t - 5, t)])
        for lab, keep in [("academic", ACAD), ("other academic", ["other academic"]), ("R2", ["R2"]),
                          ("R1", ["R1"]), ("non-academic", ["non-academic"])]:
            R = [i for i in risk if attr["tier"].get(i, "non-academic") in keep]
            f = sum(1 for i in R if i in act.get(t, set()))
            rr.append(dict(fy=t, group=lab, risk=len(R), funded=f, share=f / max(len(R), 1)))
    rr = pd.DataFrame(rr)

    itsr = []
    for c in ["active_inst", "active_acad", "active_R1", "active_R2", "active_oth", "active_nonac",
              "gini_amt", "gini_n", "top10_amt", "top50_amt", "top10_n", "top50_n",
              "fixed_top50_n", "fixed_top50_amt"]:
        itsr += [dict(set="by_fy", **r) for r in its(m, c)]
    for lab in ["all", "academic"]:
        for c in ["funded", "gini_n", "gini_amt"]:
            itsr += [dict(set=f"fixed_pop_{lab}", **r) for r in its(fp[fp["pop"] == lab], c)]
    for lab in rr["group"].unique():
        itsr += [dict(set=f"rolling_{lab}", **r) for r in its(rr[rr["group"] == lab], "share", y0=2016)]
    itsr = pd.DataFrame(itsr)

    # decomposition of the change in awards relative to FY2024
    dec = []
    n_y = a.groupby(["fy", "inst_id"]).size()
    for t in [2025, 2026]:
        b, c = n_y.loc[2024], n_y.loc[t]
        cont = b.index.intersection(c.index)
        exits = b.index.difference(c.index)
        entr = c.index.difference(b.index)
        dec.append(dict(year=t, total_change=int(c.sum() - b.sum()),
                        continuing_change=int(c[cont].sum() - b[cont].sum()),
                        exits_lost=-int(b[exits].sum()), entrants_gained=int(c[entr].sum()),
                        n_continuing=len(cont), n_exits=len(exits), n_entrants=len(entr)))
        for tr in TIERS:
            ids = lambda idx: [i for i in idx if attr["tier"].get(i, "non-academic") == tr]
            dec.append(dict(year=t, tier=tr,
                            total_change=int(c[ids(c.index)].sum() - b[ids(b.index)].sum()),
                            continuing_change=int(c[ids(cont)].sum() - b[ids(cont)].sum()),
                            exits_lost=-int(b[ids(exits)].sum()), entrants_gained=int(c[ids(entr)].sum()),
                            n_continuing=len(ids(cont)), n_exits=len(ids(exits)), n_entrants=len(ids(entr))))
    return m, fp, rr, itsr, pd.DataFrame(dec)


# ------------------------------------------------------------------ B
def expected_p(a, t, w=4):
    """Volume-conditioned probability of >= 1 new award in t for each
    institution with awards in t-w..t-1."""
    base = a[a["fy"].between(t - w, t - 1)]
    lam = base.groupby(["inst_id", "dirAbbr"]).size() / w
    nat_b = base.groupby("dirAbbr").size() / w
    nat_t = a[a["fy"] == t].groupby("dirAbbr").size()
    q = (nat_t.reindex(nat_b.index).fillna(0) / nat_b)
    mu = (lam * q.reindex(lam.index.get_level_values("dirAbbr")).values).groupby(level="inst_id").sum()
    q_all = len(a[a["fy"] == t]) / (len(base) / w)
    mu_u = lam.groupby(level="inst_id").sum() * q_all
    return (1 - np.exp(-mu)).rename("p_dir"), (1 - np.exp(-mu_u)).rename("p_uni"), q


def part_b(a, attr):
    act = {fy: set(g["inst_id"]) for fy, g in a.groupby("fy")}
    rows, qrows = [], []
    for t in range(2015, YL + 1):
        pd_, pu, q = expected_p(a, t)
        for d, v in q.items():
            qrows.append(dict(fy=t, dir=d, q=v))
        df = pd.DataFrame({"p_dir": pd_, "p_uni": pu})
        df["obs"] = [int(i in act.get(t, set())) for i in df.index]
        df["tier"] = [attr["tier"].get(i, "non-academic") for i in df.index]
        for lab, keep in [("academic", ACAD), ("R1", ["R1"]), ("R2", ["R2"]),
                          ("other academic", ["other academic"]), ("non-academic", ["non-academic"])]:
            s = df[df["tier"].isin(keep)]
            for kind in ["p_dir", "p_uni"]:
                E = s[kind].sum()
                V = (s[kind] * (1 - s[kind])).sum()
                rows.append(dict(fy=t, group=lab, bench=kind, n=len(s), obs=int(s["obs"].sum()),
                                 exp=E, sd_binom=np.sqrt(V), o_minus_e=s["obs"].sum() - E,
                                 ratio=s["obs"].sum() / E if E else np.nan))
    b = pd.DataFrame(rows)
    # compare 2025 and 2026 with 2015-2024 (distribution of the yearly gap)
    cmp = []
    for (g, k), d in b.groupby(["group", "bench"]):
        pre = d[d["fy"] <= 2024]
        lr = np.log(pre["ratio"])
        for t in [2025, 2026]:
            r = d[d["fy"] == t].iloc[0]
            z = (np.log(r["ratio"]) - lr.mean()) / lr.std(ddof=1)
            exp_adj = r["exp"] * np.exp(lr.mean())          # expected count after usual calibration
            cmp.append(dict(group=g, bench=k, year=t, obs=r["obs"], exp_raw=r["exp"],
                            exp_calibrated=exp_adj, shortfall=r["obs"] - exp_adj,
                            shortfall_rel=(r["obs"] - exp_adj) / exp_adj,
                            ratio=r["ratio"], pre_mean_ratio=float(np.exp(lr.mean())),
                            z_vs_pre=z, p_t=2 * stats.t.sf(abs(z) / np.sqrt(1 + 1 / len(lr)), len(lr) - 1),
                            rank_p=(1 + (np.abs(lr - lr.mean()) >= abs(np.log(r["ratio"]) - lr.mean())).sum())
                            / (1 + len(lr))))
    return b, pd.DataFrame(cmp), pd.DataFrame(qrows)


# ------------------------------------------------------------------ C
def inst_years(a, attr, hist, w, years):
    rows = []
    act = {fy: set(g["inst_id"]) for fy, g in a.groupby("fy")}
    dir_sh = a.groupby(["fy", "inst_id", "dirAbbr"]).size()
    for t in years:
        H = hist.window(t, w)
        p_dir, _, _ = expected_p(a, t, w)
        ds = dir_sh.loc[t - w:t - 1].groupby(level=["inst_id", "dirAbbr"]).sum()
        ds = (ds / ds.groupby(level="inst_id").transform("sum")).unstack(fill_value=0)
        for i, n in H["aw"].items():
            tr = attr["tier"].get(i, "non-academic")
            rows.append(dict(
                inst_id=i, fy=t, funded=int(i in act.get(t, set())),
                lprior=np.log1p(n), n_prior=n, lstrong=np.log1p(H["strong"].get(i, 0)),
                ldistinct=np.log1p(H["distinct"].get(i, 0)), n_strong=H["strong"].get(i, 0),
                n_distinct=H["distinct"].get(i, 0),
                collab_share=H["collab"].get(i, 0) / n, years_funded=H["years"][i],
                recency=t - H["last"][i], ndiv=len(H["divs"][i]), pexp=float(p_dir.get(i, 0.0)),
                tier=tr, R2=int(tr == "R2"), OTH=int(tr == "other academic"),
                NONAC=int(tr == "non-academic"), epscor=int(bool(attr["epscor"].get(i, False))),
                msi=int(bool(attr["msi_any"].get(i, False))),
                **{f"sh_{d}": float(ds.loc[i, d]) if i in ds.index else 0.0
                   for d in ["BIO", "CISE", "EDU", "ENG", "GEO", "MPS", "SBE", "TIP", "OD"] if d in ds.columns}))
    d = pd.DataFrame(rows)
    d["post25"] = (d["fy"] == 2025).astype(int)
    d["post26"] = (d["fy"] == 2026).astype(int)
    return d


def lpm(d, X, inter, fe_inst=False, label=""):
    q = d.copy()
    for c in inter:
        q[f"p25_{c}"] = q["post25"] * q[c]
        q[f"p26_{c}"] = q["post26"] * q[c]
    rhs = X + [f"p25_{c}" for c in inter] + [f"p26_{c}" for c in inter]
    fe = "inst_id + fy" if fe_inst else "fy"
    fit = pf.feols(f"funded ~ {' + '.join(rhs)} | {fe}", data=q, vcov={"CRV1": "inst_id"})
    coef, cov = fit.coef(), fit._vcov
    cov = pd.DataFrame(cov, index=coef.index, columns=coef.index)
    out = tidy_fx(fit, label, "funded")
    net = []
    for c in inter:
        if c in coef.index:
            for yr in ["25", "26"]:
                e, s = lincom(coef, cov, [c, f"p{yr}_{c}"])
                net.append(dict(model=label, term=c, year=2000 + int(yr), net=e, se=s,
                                p=2 * stats.norm.sf(abs(e / s))))
        else:   # absorbed by institution FE: only the interaction is identified
            for yr in ["25", "26"]:
                k = f"p{yr}_{c}"
                net.append(dict(model=label, term=c, year=2000 + int(yr), net=np.nan, se=np.nan, p=np.nan,
                                change=coef.get(k, np.nan)))
    fitted = fit.predict()
    return out, pd.DataFrame(net), float(((fitted < 0) | (fitted > 1)).mean())


def part_c(a, attr, hist, w):
    d = inst_years(a, attr, hist, w, range(2011 + w, YL + 1))
    shares = [c for c in d.columns if c.startswith("sh_")][:-1]
    base = ["lprior", "lstrong", "R2", "OTH", "NONAC", "epscor", "msi"]
    res, nets, oob = [], [], {}
    # C1 as in the first version (corrected data)
    o, n, f = lpm(d, base, base, label="C1_basic")
    res.append(o); nets.append(n); oob["C1_basic"] = f
    # C2 flexible activity, recency, volume-expected probability, portfolio
    q = d.copy()
    for k in range(2, 6):
        q[f"yrs{k}"] = (q["years_funded"] == k).astype(int)
    for k in range(2, 6):
        q[f"rec{k}"] = (q["recency"] == k).astype(int)
    q["lprior2"] = q["lprior"] ** 2
    q["lprior3"] = q["lprior"] ** 3
    flex = (["lprior", "lprior2", "lprior3", "pexp", "collab_share", "ndiv"] +
            [f"yrs{k}" for k in range(2, 6)] + [f"rec{k}" for k in range(2, 6)] + shares)
    X2 = flex + ["lstrong", "ldistinct", "R2", "OTH", "NONAC", "epscor", "msi"]
    inter2 = ["lstrong", "ldistinct", "pexp", "lprior", "R2", "OTH", "NONAC", "epscor", "msi"]
    o, n, f = lpm(q, X2, inter2, label="C2_flexible")
    res.append(o); nets.append(n); oob["C2_flexible"] = f
    # C3 institution fixed effects
    o, n, f = lpm(q, X2, inter2, fe_inst=True, label="C3_instFE")
    res.append(o); nets.append(n); oob["C3_instFE"] = f
    # C4 non-R1 institutions only, flexible
    qn = q[q["tier"] != "R1"]
    o, n, f = lpm(qn, X2, inter2, label="C4_nonR1")
    res.append(o); nets.append(n); oob["C4_nonR1"] = f
    # C5 strong ties without distinct partners (comparability with C1)
    X5 = flex + ["lstrong", "R2", "OTH", "NONAC", "epscor", "msi"]
    o, n, f = lpm(q, X5, ["lstrong", "pexp", "lprior", "R2", "OTH", "NONAC", "epscor", "msi"], label="C5_flex_strong")
    res.append(o); nets.append(n); oob["C5_flex_strong"] = f
    # predicted probabilities over observed support (C2, non-R1 academic profile)
    dd = d.assign(st=pd.cut(d["n_strong"], [-1, 0, 1, 3, 1e9], labels=["0", "1", "2-3", "4+"]),
                  period=np.where(d["fy"] == 2025, "2025", np.where(d["fy"] == 2026, "2026", "pre")))
    desc = dd.groupby(["tier", "st", "period"], observed=True)["funded"].agg(["mean", "size"]).reset_index()
    desc.columns = ["tier", "strong_partners", "period", "funded_rate", "n"]
    return d, pd.concat(res, ignore_index=True), pd.concat(nets, ignore_index=True), oob, desc


# ------------------------------------------------------------------ D
def exposures(a):
    ref = a[a["fy"].between(2021, 2024)]
    nat_pre = ref.groupby("topic").size() / 4
    nat_25 = a[a["fy"] == 2025].groupby("topic").size().reindex(nat_pre.index).fillna(0)
    own_pre = ref.groupby(["inst_id", "topic"]).size().unstack(fill_value=0) / 4
    own_25 = a[a["fy"] == 2025].groupby(["inst_id", "topic"]).size().unstack(fill_value=0)
    own_25 = own_25.reindex(index=own_pre.index, columns=own_pre.columns).fillna(0)
    lr = np.log((nat_25.values[None, :] - own_25.values + 0.5) /
                (nat_pre.values[None, :] - own_pre.values + 0.5))
    sh = own_pre.div(own_pre.sum(axis=1), axis=0)
    topic_exp = pd.Series((sh.values * lr).sum(axis=1), index=own_pre.index)
    e = ref.groupby("inst_id").agg(ps_share=("priority_sensitive", "mean"), term_rate=("terminated", "mean"))
    e["topic_exp"] = topic_exp
    e = e.fillna(e.mean())
    for c in ["ps_share", "term_rate", "topic_exp"]:
        e["z_" + c] = (e[c] - e[c].mean()) / e[c].std()
    return e


def panel(a, attr, exp, y0=Y0):
    ac = a[a["tier"].isin(ACAD) & a["fy"].between(y0, YL)]
    g = ac.groupby(["inst_id", "dirAbbr", "fy"]).agg(n=("id", "size"), amt=("amt_m", "sum")).reset_index()
    pairs = g[g["fy"] < 2025][["inst_id", "dirAbbr"]].drop_duplicates()
    grid = pairs.merge(pd.DataFrame({"fy": range(y0, YL + 1)}), how="cross")
    p = grid.merge(g, on=["inst_id", "dirAbbr", "fy"], how="left").fillna({"n": 0, "amt": 0})
    new = g.merge(pairs, how="left", indicator=True)
    excl = new[(new["_merge"] == "left_only") & (new["fy"] >= 2025)].groupby("fy").agg(
        awards=("n", "sum"), amt=("amt", "sum"), cells=("n", "size"))
    at = attr.loc[attr.index.intersection(p["inst_id"].unique())]
    p = p.merge(at[["tier", "msi_any", "epscor"]], left_on="inst_id", right_index=True)
    p = p.merge(exp, left_on="inst_id", right_index=True, how="left")
    for c in ["z_ps_share", "z_term_rate", "z_topic_exp"]:
        p[c] = p[c].fillna(0)
    p["R2"] = (p["tier"] == "R2").astype(int)
    p["OTH"] = (p["tier"] == "other academic").astype(int)
    p["msi"] = p["msi_any"].astype(int)
    p["epscor"] = p["epscor"].astype(int)
    for yr in [25, 26]:
        p[f"p{yr}"] = (p["fy"] == 2000 + yr).astype(int)
        for c in ["R2", "OTH", "msi", "epscor", "z_ps_share", "z_term_rate", "z_topic_exp"]:
            p[f"p{yr}_{c}"] = p[f"p{yr}"] * p[c]
    p["trend"] = p["fy"] - 2019
    p["trend_R2"] = p["trend"] * p["R2"]
    p["trend_OTH"] = p["trend"] * p["OTH"]
    p["pair"] = p["inst_id"] + "|" + p["dirAbbr"]
    p["dir_fy"] = p["dirAbbr"] + "|" + p["fy"].astype(str)
    return p, excl


def ppml(p, tag="", only=None):
    def terms(lst):
        return " + ".join(f"p{yr}_{c}" for yr in [25, 26] for c in lst)
    specs = {
        "M1": terms(["R2", "OTH"]),
        "M2": terms(["R2", "OTH", "msi", "epscor"]),
        "M3": terms(["R2", "OTH", "msi", "epscor", "z_ps_share", "z_term_rate", "z_topic_exp"]),
    }
    specs["M4"] = specs["M3"] + " + trend_R2 + trend_OTH"
    out = []
    for y in ["n", "amt"]:
        for m, rhs in specs.items():
            if only and m not in only:
                continue
            try:
                fit = pf.fepois(f"{y} ~ {rhs} | pair + dir_fy", data=p, vcov={"CRV1": "inst_id"})
                out.append(tidy_fx(fit, m + tag, y))
            except Exception as e:  # noqa: BLE001
                out.append(pd.DataFrame([dict(model=m + tag, outcome=y, term="ERROR", note=str(e)[:200])]))
    return pd.concat(out, ignore_index=True)


def event_study(p):
    q, cols = p.copy(), []
    for yr in range(int(p["fy"].min()), YL + 1):
        if yr == 2024:
            continue
        for tcol in ["R2", "OTH"]:
            c = f"y{yr}_{tcol}"
            q[c] = ((q["fy"] == yr) & (q[tcol] == 1)).astype(int)
            cols.append(c)
    out = []
    for y in ["n", "amt"]:
        fit = pf.fepois(f"{y} ~ {' + '.join(cols)} | pair + dir_fy", data=q, vcov={"CRV1": "inst_id"})
        out.append(tidy_fx(fit, "ES", y))
    return pd.concat(out, ignore_index=True)


# ------------------------------------------------------------------ E
def feats(mem, H, attr):
    mem = sorted(mem)
    pc = [H["pairs"].get(frozenset(p), 0) for p in itertools.combinations(mem, 2)]
    tiers = [attr["tier"].get(i, "non-academic") for i in mem]
    return dict(subrep=float(np.mean([c > 0 for c in pc])),
                act=float(np.mean([np.log1p(H["aw"].get(i, 0)) for i in mem])),
                new_member=int(any(H["aw"].get(i, 0) == 0 for i in mem)),
                same_tier=int(len(set(tiers)) == 1), has_R1=int("R1" in tiers),
                share_epscor=float(np.mean([bool(attr["epscor"].get(i, False)) for i in mem])),
                share_msi=float(np.mean([bool(attr["msi_any"].get(i, False)) for i in mem])))


def part_e(a, attr, proj, hist, w, k_ctrl=10):
    rng = random.Random(SEED)
    ev = proj[(proj["k"] >= 2) & proj["fy"].between(2011 + w, YL)]
    dir_act = a.groupby(["fy", "dirAbbr", "inst_id"]).size()
    rows = []
    for fy, g in ev.groupby("fy"):
        H = hist.window(fy, w)
        risk = sorted(H["aw"])
        wts = np.array([H["aw"][i] for i in risk], float)
        dsub = dir_act.loc[fy - w:fy - 1].groupby(level=["dirAbbr", "inst_id"]).sum()
        for sid, mem, dr in zip(g["project_id"], g["members"], g["dir"]):
            k = len(mem)
            f1 = feats(mem, H, attr)
            rows.append(dict(scheme="uniform", stratum=sid, fy=fy, y=1, k=k, **f1))
            rows.append(dict(scheme="matched", stratum=sid, fy=fy, y=1, k=k, **f1))
            for _ in range(k_ctrl):
                rows.append(dict(scheme="uniform", stratum=sid, fy=fy, y=0, k=k,
                                 **feats(rng.sample(risk, k), H, attr)))
            if dr in dsub.index.get_level_values(0):
                pool = dsub.loc[dr]
                ids, pw = pool.index.values, pool.values.astype(float)
                if len(ids) >= k:
                    nprng = np.random.default_rng(rng.randrange(1 << 30))
                    for _ in range(k_ctrl):
                        s = nprng.choice(ids, size=k, replace=False, p=pw / pw.sum())
                        rows.append(dict(scheme="matched", stratum=sid, fy=fy, y=0, k=k,
                                         **feats(list(s), H, attr)))
    d = pd.DataFrame(rows)
    X = ["subrep", "act", "same_tier", "has_R1", "share_epscor", "share_msi"]
    res, auc = [], []
    for sch, ds in d.groupby("scheme"):
        ds = ds[ds.groupby("stratum")["y"].transform("size") > 1].copy()
        for yr in [25, 26]:
            for c in X:
                ds[f"p{yr}_{c}"] = (ds["fy"] == 2000 + yr) * ds[c]
        cols = X + [f"p{yr}_{c}" for yr in [25, 26] for c in X]
        r = ConditionalLogit(ds["y"], ds[cols], groups=ds["stratum"]).fit(disp=0)
        res.append(pd.DataFrame({"scheme": sch, "term": cols, "coef": r.params.values,
                                 "se": r.bse.values, "p": r.pvalues.values,
                                 "n_events": ds["stratum"].nunique()}))
        # out-of-year discrimination: fit on years < t, score year t
        for t in range(2011 + w + 3, YL + 1):
            tr, te = ds[ds["fy"] < t], ds[ds["fy"] == t]
            if te.empty:
                continue
            rt = ConditionalLogit(tr["y"], tr[X], groups=tr["stratum"]).fit(disp=0)
            s = te[X].values @ rt.params.values
            pos, neg = s[te["y"].values == 1], s[te["y"].values == 0]
            u = stats.mannwhitneyu(pos, neg).statistic / (len(pos) * len(neg))
            auc.append(dict(scheme=sch, fy=t, auc=u))
    desc = d[d["y"] == 1].drop_duplicates("stratum").groupby("fy")[["subrep", "new_member", "same_tier"]].mean()
    return pd.concat(res, ignore_index=True), pd.DataFrame(auc), desc


# ------------------------------------------------------------------ F
def mixing(edges, tier_of, classes, scheme):
    idx = {c: j for j, c in enumerate(classes)}
    e = np.zeros((len(classes), len(classes)))
    for mem in edges:
        k = len(mem)
        w = 1.0 / (k - 1) if scheme == "participant" else 2.0 / (k * (k - 1))
        for x, y in itertools.combinations(mem, 2):
            i, j = idx[tier_of(x)], idx[tier_of(y)]
            e[i, j] += w
            e[j, i] += w
    return e


def assort(e):
    if e.sum() == 0:
        return np.nan
    e = e / e.sum()
    ab = (e.sum(0) * e.sum(1)).sum()
    return (np.trace(e) - ab) / (1 - ab)


def curveball(edges, rng, n_trades):
    E = [set(x) for x in edges]
    m = len(E)
    for _ in range(n_trades):
        i, j = rng.randrange(m), rng.randrange(m)
        if i == j:
            continue
        x, y = E[i], E[j]
        xi, yj = list(x - y), list(y - x)
        if not xi or not yj:
            continue
        pool = xi + yj
        rng.shuffle(pool)
        common = x & y
        E[i], E[j] = common | set(pool[:len(xi)]), common | set(pool[len(xi):])
    return E


def part_f(proj, attr, n_null=100):
    rng = random.Random(SEED)
    t4 = lambda i: attr["tier"].get(i, "non-academic")
    rows, qw = [], []
    for fy, g in proj[(proj["k"] >= 2) & proj["fy"].between(Y0, YL)].groupby("fy"):
        edges = list(g["members"])
        r = dict(fy=fy, n_edges=len(edges),
                 share_projects_spanning_tiers=np.mean([len({t4(i) for i in m}) > 1 for m in edges]))
        for sch in ["participant", "project"]:
            e = mixing(edges, t4, TIERS, sch)
            r[f"r_{sch}"] = assort(e)
            r[f"cross_weight_{sch}"] = 1 - np.trace(e) / e.sum()
            if sch == "participant":
                for i, x in enumerate(TIERS):
                    for j, y in enumerate(TIERS):
                        if j >= i:
                            qw.append(dict(fy=fy, tier_a=x, tier_b=y, weight=e[i, j]))
        nulls = {"participant": [], "project": []}
        for _ in range(n_null):
            E = curveball(edges, rng, 5 * len(edges))
            for sch in nulls:
                nulls[sch].append(assort(mixing(E, t4, TIERS, sch)))
        for sch, v in nulls.items():
            r[f"null_mean_{sch}"] = np.mean(v)
            r[f"z_{sch}"] = (r[f"r_{sch}"] - np.mean(v)) / np.std(v)
        rows.append(r)
    df = pd.DataFrame(rows)
    it = []
    for c in ["r_participant", "r_project", "share_projects_spanning_tiers", "cross_weight_participant",
              "z_participant", "z_project"]:
        it += its(df, c)
    return df, pd.DataFrame(it), pd.DataFrame(qw)


# ------------------------------------------------------------------ G
def part_g(a, attr):
    act = {fy: set(g["inst_id"]) for fy, g in a.groupby("fy")}
    rows = []
    for t in range(2015, YL + 1):
        exits = act[t - 2] - act[t - 1]
        for lab, keep in [("academic", ACAD), ("R1", ["R1"]), ("R2", ["R2"]),
                          ("other academic", ["other academic"]), ("non-academic", ["non-academic"])]:
            ex = [i for i in exits if attr["tier"].get(i, "non-academic") in keep]
            back = sum(1 for i in ex if i in act[t])
            rows.append(dict(fy=t, group=lab, absent_prev=len(ex), returned=back,
                             return_rate=back / max(len(ex), 1)))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--proc", default="data/processed")
    ap.add_argument("--res", default="data/results")
    ap.add_argument("--win", type=int, default=5)
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--no-epscor-prog", action="store_true")
    ap.add_argument("--quick", action="store_true", help="skip hyperevent and mixing analyses")
    args = ap.parse_args()
    os.makedirs(args.res, exist_ok=True)
    R = lambda n: os.path.join(args.res, n)

    a, attr, proj = load(args.proc, strict_map=args.strict, drop_epscor_prog=args.no_epscor_prog)
    a = a[a["fy"].between(2011, YL)].copy()
    hist = History(a, proj)
    L = [f"awards FY2011-{YL}: {len(a)}; institutions: {a['inst_id'].nunique()}; "
         f"multi-institution projects: {(proj['k'] >= 2).sum()}"]

    m, fp, rr, itsr, dec = part_a(a, attr)
    m.to_csv(R("A_by_fy.csv"), index=False); fp.to_csv(R("A_fixed_pop.csv"), index=False)
    rr.to_csv(R("A_rolling.csv"), index=False); itsr.to_csv(R("A_its.csv"), index=False)
    dec.to_csv(R("A_decomposition.csv"), index=False)
    L += ["\nA by FY:", m.round(4).to_string(index=False),
          "\nA ITS:", itsr.round(4).to_string(index=False),
          "\nA rolling risk sets:", rr.pivot(index="fy", columns="group", values="share").round(3).to_string(),
          "\nA decomposition vs FY2024:", dec.to_string(index=False)]

    b, bc, bq = part_b(a, attr)
    b.to_csv(R("B_benchmark_by_fy.csv"), index=False); bc.to_csv(R("B_benchmark_compare.csv"), index=False)
    bq.to_csv(R("B_dir_factors.csv"), index=False)
    L += ["\nB volume-conditioned benchmark (directorate factors):",
          b[b["bench"] == "p_dir"].pivot(index="fy", columns="group", values="ratio").round(4).to_string(),
          "\nB FY2025/FY2026 against 2015-2024:", bc.round(4).to_string(index=False)]

    d, cres, cnet, oob, cdesc = part_c(a, attr, hist, args.win)
    cres.to_csv(R("C_lpm.csv"), index=False); cnet.to_csv(R("C_net_slopes.csv"), index=False)
    cdesc.to_csv(R("C_funded_rates.csv"), index=False)
    d.to_parquet(R("C_inst_years.parquet"), index=False)
    L += [f"\nC institution-years: {len(d)} (window {args.win}); fitted outside [0,1]: {oob}",
          "\nC net slopes:", cnet.round(4).to_string(index=False),
          "\nC coefficients:",
          cres[["model", "term", "Estimate", "Std. Error", "Pr(>|t|)", "nobs"]].round(4).to_string(index=False)]

    exp = exposures(a)
    p, excl = panel(a, attr, exp)
    mod = ppml(p)
    pfs, _ = panel(a[a["febsep"]], attr, exp)
    mod = pd.concat([mod, ppml(pfs, "_FebSep", only=["M3", "M4"])], ignore_index=True)
    for y0 in [2016, 2019]:
        py, _ = panel(a, attr, exp, y0=y0)
        mod = pd.concat([mod, ppml(py, f"_from{y0}", only=["M4"])], ignore_index=True)
    mod.to_csv(R("D_ppml.csv"), index=False)
    es = event_study(p)
    es.to_csv(R("D_eventstudy.csv"), index=False)
    excl.to_csv(R("D_excluded_new_cells.csv"))
    cols = [c for c in ["model", "outcome", "term", "Estimate", "Std. Error", "Pr(>|t|)", "nobs"] if c in mod.columns]
    L += [f"\nD panel rows {len(p)}, institutions {p['inst_id'].nunique()}, cells {p['pair'].nunique()}",
          "awards in FY2025-26 at institution x directorate cells new after 2024 (excluded):", excl.to_string(),
          "\nD PPML:", mod[cols].round(4).to_string(index=False),
          "\nD event study:", es[cols].round(4).to_string(index=False)]

    if not args.quick:
        e_res, e_auc, e_desc = part_e(a, attr, proj, hist, args.win)
        e_res.to_csv(R("E_rhem.csv"), index=False); e_auc.to_csv(R("E_auc.csv"), index=False)
        L += ["\nE hyperevent model:", e_res.round(4).to_string(index=False),
              "\nE AUC:", e_auc.round(4).to_string(index=False),
              "\nE observed events:", e_desc.round(3).to_string()]
        f_df, f_its, f_qw = part_f(proj, attr)
        f_df.to_csv(R("F_mixing.csv"), index=False); f_its.to_csv(R("F_its.csv"), index=False)
        f_qw.to_csv(R("F_quotient_weights.csv"), index=False)
        L += ["\nF mixing:", f_df.round(4).to_string(index=False), "\nF ITS:", f_its.round(4).to_string(index=False)]
    g = part_g(a, attr)
    g.to_csv(R("G_reentry.csv"), index=False)
    L += ["\nG return after a year without a new award:",
          g.pivot(index="fy", columns="group", values="return_rate").round(3).to_string()]

    txt = "\n".join(L)
    with open(R("summary.txt"), "w") as fh:
        fh.write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
