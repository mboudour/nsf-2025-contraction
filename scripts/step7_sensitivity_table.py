#!/usr/bin/env python3
"""Step 7 (revised). Key estimates across the main run and the sensitivity runs."""
import os
import pandas as pd

RUNS = [("Main", "data/results"), ("Transfers: 600-character rule", "data/sens/transfer_prefix"),
        ("Transfers: none removed", "data/sens/transfer_none"), ("Strict institution mapping", "data/sens/strict_map"),
        ("EPSCoR programme awards removed", "data/sens/no_epscor_prog"), ("History window 3 years", "data/sens/win3"),
        ("History window 7 years", "data/sens/win7")]


def get(path):
    out = {}
    b = pd.read_csv(os.path.join(path, "B_benchmark_compare.csv"))
    b = b[(b["bench"] == "p_dir")]
    for g in ["other academic", "R2"]:
        for yr in [2025, 2026]:
            r = b[(b["group"] == g) & (b["year"] == yr)].iloc[0]
            out[f"excess_{g}_{yr}"] = (r["shortfall_rel"], r["p_t"])
    c = pd.read_csv(os.path.join(path, "C_lpm.csv"))
    for mdl in ["C2_flexible", "C3_instFE"]:
        for yr in [25, 26]:
            r = c[(c["model"] == mdl) & (c["term"] == f"p{yr}_lstrong")].iloc[0]
            out[f"{mdl}_strong_{yr}"] = (r["Estimate"], r["Pr(>|t|)"])
    d = pd.read_csv(os.path.join(path, "D_ppml.csv"))
    for mdl, t in [("M3", "p25_OTH"), ("M3", "p26_OTH"), ("M4", "p25_OTH"), ("M3", "p25_epscor"),
                   ("M3", "p25_z_term_rate")]:
        r = d[(d["model"] == mdl) & (d["outcome"] == "n") & (d["term"] == t)].iloc[0]
        out[f"{mdl}_{t}"] = (r["Estimate"], r["Pr(>|t|)"])
    return out


rows = []
for lab, p in RUNS:
    for k, (e, pv) in get(p).items():
        rows.append(dict(run=lab, quantity=k, estimate=e, p=pv))
df = pd.DataFrame(rows)
df.to_csv("data/results/sensitivity_table.csv", index=False)
wide = df.assign(cell=df.apply(lambda r: f"{r.estimate:.3f} ({r.p:.3g})", axis=1)).pivot(
    index="quantity", columns="run", values="cell")[[r for r, _ in RUNS]]
print(wide.to_string())
