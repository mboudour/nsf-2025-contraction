#!/usr/bin/env python3
"""Step 8a. Robustness checks for the Supplementary Information.

Reuses the functions of step6_rq1_rq2.py and step7_rq3_rq4.py (same folder).

 R1  FY2011 baseline: RQ1 concentration metrics and the fixed-population
     concentration (RQ1b) with trends fitted on 2011-2024 instead of 2013-2024.
 R2  History window of 3 and 7 years (main: 5) for RQ3a (RHEM) and RQ3b
     (institution linear probability model).
 R3  Hyperlink-prediction performance across years: for each FY t in
     2017-2025 a logit fitted on FY t-1 hyperevents and their size-matched
     random non-events (features from the preceding window) scores the FY t
     hyperevents against their own controls; AUC per year, with an
     interrupted time series on AUC. A drop in 2025 would mean that funded
     collaborations became less predictable from past collaboration.

Output: data/results/si_r1_baseline2011.csv, si_r2_windows.csv,
        si_r3_hyperlink_auc.csv;  step8a_summary.txt
"""
import os
import random
import sys

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import step6_rq1_rq2 as s6  # noqa: E402
import step7_rq3_rq4 as s7  # noqa: E402

RES = os.path.join("data", "results")
FEATS = ["subrep", "pair_fam", "act", "same_tier", "has_R1", "share_epscor", "share_msi"]


def r1_baseline_2011():
    s6.Y0 = 2011
    a = s6.load()
    m = s6.rq1_metrics(a)
    rows = [dict(check="RQ1 metrics, trend 2011-2024", **s6.its(m, c))
            for c in ["gini_amt", "gini_n", "top10_amt", "top50_amt", "top10_n", "top50_n",
                      "gini_within_dir", "active_inst"]]
    inst, attr, proj, aa = s7.load()
    aa = aa[aa["fy"].between(2011, 2025)].copy()
    aa["amt"] = aa["estimatedTotalAmt"].fillna(0)
    pop = aa.loc[aa["fy"] < 2025, "inst_id"].unique()
    acad = [i for i in pop if attr["tier"].get(i, "non-academic") != "non-academic"]
    tab = aa.groupby(["inst_id", "fy"]).agg(n=("id", "size"), amt=("amt", "sum")).reset_index()
    fr = []
    for fy in range(2011, 2026):
        g = tab[tab["fy"] == fy].set_index("inst_id")
        n = g["n"].reindex(acad).fillna(0)
        x = g["amt"].reindex(acad).fillna(0)
        fr.append(dict(fy=fy, funded=int((n > 0).sum()), gini_n=s7.gini(n), gini_amt=s7.gini(x)))
    fr = pd.DataFrame(fr)
    rows += [dict(check="RQ1b academic fixed population, trend 2011-2024", **s7.its(fr, c, y0=2011))
             for c in ["funded", "gini_n", "gini_amt"]]
    return pd.DataFrame(rows), attr, proj


def r2_windows(attr, proj):
    out = []
    for w in [3, 7]:
        s7.WIN = w
        hist = s7.build_history(proj)
        r3a, _, _, n_ev = s7.rq3a(proj, attr, hist)
        r3b, n3b = s7.rq3b(proj, attr, hist)
        r3a.insert(0, "model", "RQ3a RHEM")
        r3b.insert(0, "model", "RQ3b LPM")
        for d in (r3a, r3b):
            d.insert(0, "window", w)
            out.append(d)
    s7.WIN = 5
    return pd.concat(out, ignore_index=True)


def case_control(proj, attr, hist, fy, rng):
    node_y, pair_y, set_y = hist
    nodes, pairs, sets = s7.window(node_y, fy), s7.window(pair_y, fy), s7.window(set_y, fy)
    risk = sorted(nodes)
    ev = proj[(proj["k"] >= 2) & (proj["fy"] == fy)]
    rows = []
    for mem in ev["members"]:
        k = len(mem)
        rows.append(dict(y=1, **s7.feats(mem, nodes, pairs, sets, attr)))
        for _ in range(s7.K_CTRL):
            rows.append(dict(y=0, **s7.feats(rng.sample(risk, k), nodes, pairs, sets, attr)))
    return pd.DataFrame(rows)


def r3_hyperlink(attr, proj):
    rng = random.Random(s7.SEED)
    hist = s7.build_history(proj)
    data = {fy: case_control(proj, attr, hist, fy, rng) for fy in range(2016, 2026)}
    rows = []
    for fy in range(2017, 2026):
        tr, te = data[fy - 1], data[fy]
        Xtr = sm.add_constant(tr[FEATS], has_constant="add")
        Xte = sm.add_constant(te[FEATS], has_constant="add")
        fit = sm.Logit(tr["y"], Xtr).fit(disp=0, method="lbfgs", maxiter=500)
        auc = roc_auc_score(te["y"], fit.predict(Xte))
        auc_sub = roc_auc_score(te["y"], te["subrep"] + 1e-6 * te["act"])
        rows.append(dict(fy=fy, n_events=int(te["y"].sum()), auc_model=auc, auc_subrep_only=auc_sub))
    df = pd.DataFrame(rows)
    its = pd.DataFrame([s7.its(df, c, y0=2017) for c in ["auc_model", "auc_subrep_only"]])
    return df, its


def main():
    os.makedirs(RES, exist_ok=True)
    L = []
    r1, attr, proj = r1_baseline_2011()
    r1.to_csv(os.path.join(RES, "si_r1_baseline2011.csv"), index=False)
    L += ["R1 FY2011 baseline (interrupted time series):", r1.round(4).to_string(index=False)]

    r2 = r2_windows(attr, proj)
    r2.to_csv(os.path.join(RES, "si_r2_windows.csv"), index=False)
    key = r2[r2["term"].str.startswith("post_")]
    L += ["\nR2 history windows 3 and 7 years (2025 interactions; main analysis uses 5):",
          key.round(4).to_string(index=False)]

    r3, r3i = r3_hyperlink(attr, proj)
    r3.to_csv(os.path.join(RES, "si_r3_hyperlink_auc.csv"), index=False)
    L += ["\nR3 hyperlink prediction AUC by FY (train t-1, test t):", r3.round(4).to_string(index=False),
          "\nR3 interrupted time series on AUC (trend 2017-2024; few points, read with care):",
          r3i.round(4).to_string(index=False)]

    txt = "\n".join(L)
    with open("step8a_summary.txt", "w") as fh:
        fh.write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
