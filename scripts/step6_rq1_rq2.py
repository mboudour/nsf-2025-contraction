#!/usr/bin/env python3
"""Step 6 of 8. RQ1 (concentration) and RQ2 (who lost), FY2013-FY2025.

RQ1  Per FY, across institutions (inst_id): Gini and HHI of award dollars,
     top-10 / top-50 shares of awards and dollars, active institutions, and a
     within-directorate Gini (directorates weighted by their 2013-24 dollar
     shares, so shifts between directorates do not drive it).
     Interrupted time series: linear trend fitted on 2013-2024, FY2025
     prediction interval, standardized FY2025 residual; placebo years
     2017-2024 (trend on the preceding years only) give the null distribution.
     Variant "FebSep": only awards dated Feb-Sep in every FY (the 2025 shock
     window, same months each year).

RQ2  Institution x directorate x FY panel of award counts and dollars
     (academic institutions; pairs with any award in 2013-24; zeros filled).
     PPML (pyfixest.fepois) with inst x directorate FE and directorate x FY FE,
     SE clustered by institution. post = FY2025.
       M1 post x {R2, other academic}          (reference: R1)
       M2 M1 + post x MSI + post x EPSCoR
       M3 M2 + post x exposures (z-scores, measured on FY2021-24 awards):
              priority-sensitive share, termination rate, and topic
              shift-share exposure  sum_k s_ik * log(national 2025/2021-24
              ratio of awards in NMF topic k)
       M4 M3 + tier-specific linear trends
       M3_FebSep  M3 on Feb-Sep awards only
     Event study: FY x {R2, other academic} (reference FY2024), M1 FE.

Input : data/processed/awards_analysis.parquet, award_topics.parquet,
        institutions_class.csv
Output: data/results/rq1_by_fy.csv, rq1_its.csv, rq2_models.csv,
        rq2_eventstudy.csv, rq2_tier_shares.csv;  step6_summary.txt
"""
import os

import numpy as np
import pandas as pd
from scipy import stats

import pyfixest as pf

PROC = os.path.join("data", "processed")
RES = os.path.join("data", "results")
Y0, Y1 = 2013, 2025


def read(name, **kw):
    p = os.path.join(PROC, name + ".parquet")
    if os.path.exists(p):
        return pd.read_parquet(p)
    return pd.read_csv(os.path.join(PROC, name + ".csv.gz"), **kw)


def gini(x):
    x = np.sort(np.asarray(x, float))
    x = x[x > 0]
    n = len(x)
    if n == 0:
        return np.nan
    return (2 * np.sum(np.arange(1, n + 1) * x) / (n * x.sum())) - (n + 1) / n


def load():
    a = read("awards_analysis", dtype={"id": str})
    t = read("award_topics", dtype={"id": str})
    inst = pd.read_csv(os.path.join(PROC, "institutions_class.csv"), dtype={"inst_key_c": str})
    a["id"] = a["id"].astype(str).str.zfill(7)
    t["id"] = t["id"].astype(str).str.zfill(7)
    a = a.merge(t[["id", "priority_sensitive", "terminated", "topic"]], on="id", how="left")
    a = a.merge(inst[["inst_key_c", "inst_id", "tier", "msi_any", "epscor"]], on="inst_key_c", how="left")
    a = a[a["fy"].between(Y0, Y1)].copy()
    a["amt_m"] = a["estimatedTotalAmt"].fillna(0) / 1e6
    a["date"] = pd.to_datetime(a["date"])
    a["febsep"] = a["date"].dt.month.between(2, 9)
    return a


# ---------------------------------------------------------------- RQ1
def rq1_metrics(a):
    rows = []
    base_w = a[a["fy"] < 2025].groupby("dirAbbr")["amt_m"].sum()
    base_w = base_w / base_w.sum()
    for fy, g in a.groupby("fy"):
        by_i = g.groupby("inst_id").agg(n=("id", "size"), amt=("amt_m", "sum"))
        s_amt = by_i["amt"] / by_i["amt"].sum()
        s_n = by_i["n"] / by_i["n"].sum()
        wg = sum(base_w.get(d, 0) * gini(gd.groupby("inst_id")["amt_m"].sum())
                 for d, gd in g.groupby("dirAbbr"))
        rows.append(dict(
            fy=fy, active_inst=len(by_i), awards=int(by_i["n"].sum()), amount_m=by_i["amt"].sum(),
            gini_amt=gini(by_i["amt"]), gini_n=gini(by_i["n"]), hhi_amt=float((s_amt ** 2).sum()),
            top10_amt=s_amt.nlargest(10).sum(), top50_amt=s_amt.nlargest(50).sum(),
            top10_n=s_n.nlargest(10).sum(), top50_n=s_n.nlargest(50).sum(),
            gini_within_dir=wg))
    return pd.DataFrame(rows)


def its(df, col):
    pre = df[df["fy"] < 2025]
    x, y = pre["fy"].values.astype(float), pre[col].values.astype(float)
    res = stats.linregress(x, y)
    n = len(x)
    resid = y - (res.intercept + res.slope * x)
    s = np.sqrt((resid ** 2).sum() / (n - 2))
    x0 = 2025.0
    se_pred = s * np.sqrt(1 + 1 / n + (x0 - x.mean()) ** 2 / ((x - x.mean()) ** 2).sum())
    yhat = res.intercept + res.slope * x0
    yobs = float(df.loc[df["fy"] == 2025, col].iloc[0])
    tval = (yobs - yhat) / se_pred
    p = 2 * stats.t.sf(abs(tval), n - 2)
    # placebo: each year 2017-2024 predicted from the years before it
    plac = []
    for yr in range(2017, 2025):
        q = df[df["fy"] < yr]
        xq, yq = q["fy"].values.astype(float), q[col].values.astype(float)
        r = stats.linregress(xq, yq)
        rq = yq - (r.intercept + r.slope * xq)
        sq = np.sqrt((rq ** 2).sum() / (len(xq) - 2))
        sp = sq * np.sqrt(1 + 1 / len(xq) + (yr - xq.mean()) ** 2 / ((xq - xq.mean()) ** 2).sum())
        plac.append((float(df.loc[df["fy"] == yr, col].iloc[0]) - (r.intercept + r.slope * yr)) / sp)
    plac = np.array(plac)
    p_plac = (1 + (np.abs(plac) >= abs(tval)).sum()) / (1 + len(plac))
    return dict(metric=col, obs_2025=yobs, pred_2025=yhat, diff=yobs - yhat, t=tval, p=p,
                max_abs_placebo_t=np.abs(plac).max(), p_placebo=p_plac)


# ---------------------------------------------------------------- RQ2
def exposures(a):
    ref = a[a["fy"].between(2021, 2024)]
    nat = a.groupby(["fy", "topic"]).size().unstack(fill_value=0)
    ratio = (nat.loc[2025] + 0.5) / (nat.loc[2021:2024].mean() + 0.5)
    lr = np.log(ratio)
    sh = ref.groupby(["inst_id", "topic"]).size().unstack(fill_value=0)
    sh = sh.div(sh.sum(axis=1), axis=0)
    topic_exp = (sh * lr.reindex(sh.columns).values).sum(axis=1)
    e = ref.groupby("inst_id").agg(ps_share=("priority_sensitive", "mean"),
                                   term_rate=("terminated", "mean"))
    e["topic_exp"] = topic_exp
    e = e.fillna(e.mean())
    for c in ["ps_share", "term_rate", "topic_exp"]:
        e["z_" + c] = (e[c] - e[c].mean()) / e[c].std()
    return e


def panel(a, exp):
    ac = a[a["tier"].isin(["R1", "R2", "other academic"])]
    g = ac.groupby(["inst_id", "dirAbbr", "fy"]).agg(n=("id", "size"), amt=("amt_m", "sum")).reset_index()
    pairs = g[g["fy"] < 2025][["inst_id", "dirAbbr"]].drop_duplicates()
    grid = pairs.merge(pd.DataFrame({"fy": range(Y0, Y1 + 1)}), how="cross")
    p = grid.merge(g, on=["inst_id", "dirAbbr", "fy"], how="left").fillna({"n": 0, "amt": 0})
    attrs = ac.groupby("inst_id").agg(tier=("tier", "first"), msi=("msi_any", "first"),
                                      epscor=("epscor", "first"))
    p = p.merge(attrs, left_on="inst_id", right_index=True).merge(
        exp, left_on="inst_id", right_index=True, how="left")
    for c in ["z_ps_share", "z_term_rate", "z_topic_exp"]:
        p[c] = p[c].fillna(0)
    p["post"] = (p["fy"] == 2025).astype(int)
    p["R2"] = (p["tier"] == "R2").astype(int)
    p["OTH"] = (p["tier"] == "other academic").astype(int)
    p["msi"] = p["msi"].astype(bool).astype(int)
    p["epscor"] = p["epscor"].astype(bool).astype(int)
    for c in ["R2", "OTH", "msi", "epscor", "z_ps_share", "z_term_rate", "z_topic_exp"]:
        p["post_" + c] = p["post"] * p[c]
    p["trend"] = p["fy"] - 2019
    p["trend_R2"] = p["trend"] * p["R2"]
    p["trend_OTH"] = p["trend"] * p["OTH"]
    p["pair"] = p["inst_id"] + "|" + p["dirAbbr"]
    p["dir_fy"] = p["dirAbbr"] + "|" + p["fy"].astype(str)
    return p


def run_models(p, tag=""):
    specs = {
        "M1": "post_R2 + post_OTH",
        "M2": "post_R2 + post_OTH + post_msi + post_epscor",
        "M3": "post_R2 + post_OTH + post_msi + post_epscor + post_z_ps_share + post_z_term_rate + post_z_topic_exp",
        "M4": "post_R2 + post_OTH + post_msi + post_epscor + post_z_ps_share + post_z_term_rate + post_z_topic_exp + trend_R2 + trend_OTH",
    }
    out = []
    for y in ["n", "amt"]:
        for m, rhs in specs.items():
            if tag and m != "M3":
                continue
            try:
                fit = pf.fepois(f"{y} ~ {rhs} | pair + dir_fy", data=p, vcov={"CRV1": "inst_id"})
                td = fit.tidy().reset_index().rename(columns={"index": "term", "Coefficient": "term"})
                td.insert(0, "model", m + tag)
                td.insert(1, "outcome", y)
                td["nobs"] = fit._N
                out.append(td)
            except Exception as e:
                out.append(pd.DataFrame([{"model": m + tag, "outcome": y, "term": "ERROR", "Estimate": np.nan,
                                          "note": str(e)[:200]}]))
    return pd.concat(out, ignore_index=True)


def event_study(p):
    q = p.copy()
    cols = []
    for yr in range(Y0, Y1 + 1):
        if yr == 2024:
            continue
        for tcol in ["R2", "OTH"]:
            c = f"y{yr}_{tcol}"
            q[c] = ((q["fy"] == yr) & (q[tcol] == 1)).astype(int)
            cols.append(c)
    out = []
    for y in ["n", "amt"]:
        fit = pf.fepois(f"{y} ~ {' + '.join(cols)} | pair + dir_fy", data=q, vcov={"CRV1": "inst_id"})
        td = fit.tidy().reset_index().rename(columns={"index": "term", "Coefficient": "term"})
        td.insert(0, "outcome", y)
        out.append(td)
    return pd.concat(out, ignore_index=True)


def fmt(df):
    c = [x for x in ["model", "outcome", "term", "Estimate", "Std. Error", "Pr(>|t|)", "nobs"] if x in df.columns]
    d = df[c].copy()
    for x in ["Estimate", "Std. Error"]:
        if x in d:
            d[x] = d[x].round(3)
    if "Pr(>|t|)" in d:
        d["Pr(>|t|)"] = d["Pr(>|t|)"].map(lambda v: f"{v:.1e}" if pd.notna(v) else "")
    return d.to_string(index=False)


def main():
    os.makedirs(RES, exist_ok=True)
    a = load()
    L = [f"awards FY{Y0}-{Y1}: {len(a)}; institutions: {a['inst_id'].nunique()}"]

    # RQ1
    m_all = rq1_metrics(a)
    m_fs = rq1_metrics(a[a["febsep"]])
    m_all.to_csv(os.path.join(RES, "rq1_by_fy.csv"), index=False)
    m_fs.to_csv(os.path.join(RES, "rq1_by_fy_febsep.csv"), index=False)
    cols = ["gini_amt", "gini_n", "hhi_amt", "top10_amt", "top50_amt", "top10_n", "top50_n",
            "gini_within_dir", "active_inst"]
    its_rows = [dict(window="all", **its(m_all, c)) for c in cols] + \
               [dict(window="FebSep", **its(m_fs, c)) for c in cols]
    itsd = pd.DataFrame(its_rows)
    itsd.to_csv(os.path.join(RES, "rq1_its.csv"), index=False)
    L.append("\nRQ1 metrics by FY (all months):")
    L.append(m_all.round(4).to_string(index=False))
    L.append("\nRQ1 interrupted time series (trend 2013-2024 -> FY2025):")
    L.append(itsd.round(4).to_string(index=False))

    # RQ2 descriptive
    ts = (a.groupby(["fy", "tier"]).agg(n=("id", "size"), amt=("amt_m", "sum")).reset_index())
    ts["share_n"] = ts["n"] / ts.groupby("fy")["n"].transform("sum")
    ts["share_amt"] = ts["amt"] / ts.groupby("fy")["amt"].transform("sum")
    ts.to_csv(os.path.join(RES, "rq2_tier_shares.csv"), index=False)
    L.append("\nRQ2 tier shares of awards (rows FY, cols tier):")
    L.append(ts.pivot(index="fy", columns="tier", values="share_n").round(3).to_string())
    L.append("\nRQ2 award counts by tier, FY2024 -> FY2025 change:")
    piv = ts.pivot(index="fy", columns="tier", values="n")
    L.append((piv.loc[2025] / piv.loc[2024] - 1).round(3).to_string())

    # RQ2 models
    exp = exposures(a)
    p = panel(a, exp)
    L.append(f"\nPanel: {len(p)} rows, {p['inst_id'].nunique()} institutions, {p['pair'].nunique()} inst x dir pairs")
    mod = run_models(p)
    pfs = panel(a[a["febsep"]], exp)
    mod = pd.concat([mod, run_models(pfs, tag="_FebSep")], ignore_index=True)
    mod.to_csv(os.path.join(RES, "rq2_models.csv"), index=False)
    L.append("\nRQ2 PPML models (coef = log change in 2025 relative to R1 / per SD):")
    L.append(fmt(mod))
    es = event_study(p)
    es.to_csv(os.path.join(RES, "rq2_eventstudy.csv"), index=False)
    L.append("\nRQ2 event study (reference FY2024; first rows = counts):")
    L.append(fmt(es.rename(columns={"outcome": "model"})))

    txt = "\n".join(L)
    with open("step6_summary.txt", "w") as f:
        f.write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
