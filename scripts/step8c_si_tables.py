#!/usr/bin/env python3
"""Step 8c. LaTeX tables for the Supplementary Information, generated from
data/results (Steps 5-8a), so that no number is copied by hand.

Output: manuscript/si_tables/S1_flags.tex ... S11_topics.tex
        (read by manuscript/nsf2025_SI.tex via \\input)
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import step7_rq3_rq4 as s7  # noqa: E402

RES = os.path.join("data", "results")
PROC = os.path.join("data", "processed")
OUT = os.path.join("manuscript", "si_tables")

TERM = {
    "post_R2": "R2", "post_OTH": "Other academic", "post_NONAC": "Non-academic",
    "post_msi": "Minority-serving", "post_epscor": "EPSCoR",
    "post_z_ps_share": "Priority-sensitive share (z)", "post_z_term_rate": "Termination exposure (z)",
    "post_z_topic_exp": "Topic exposure (z)", "trend_R2": "Trend $\\times$ R2", "trend_OTH": "Trend $\\times$ other academic",
    "post_lprior": "Prior projects (log)", "post_lstrong": "Strong-tie partners (log)",
    "post_subrep": "Shared-pair share", "post_act": "Member activity (log)", "post_same_tier": "Single tier",
    "post_has_R1": "Includes R1", "post_share_epscor": "EPSCoR share", "post_share_msi": "Minority-serving share",
    "subrep": "Shared-pair share", "act": "Member activity (log)", "same_tier": "Single tier",
    "has_R1": "Includes R1", "share_epscor": "EPSCoR share", "share_msi": "Minority-serving share",
    "lprior": "Prior projects (log)", "lstrong": "Strong-tie partners (log)", "R2": "R2",
    "OTH": "Other academic", "NONAC": "Non-academic", "epscor": "EPSCoR", "msi": "Minority-serving",
}
METRIC = {
    "gini_amt": "Gini, dollars", "gini_n": "Gini, awards", "hhi_amt": "HHI, dollars",
    "top10_amt": "Top-10 share, dollars", "top50_amt": "Top-50 share, dollars",
    "top10_n": "Top-10 share, awards", "top50_n": "Top-50 share, awards",
    "gini_within_dir": "Gini within directorate, dollars", "active_inst": "Funded institutions",
    "funded": "Funded institutions", "r_tier": "Tier assortativity (4 tiers)",
    "r_R1": "Assortativity, R1 vs non-R1", "cross_tier_share": "Cross-tier share",
    "z_tier": "$z$, 4 tiers", "z_R1": "$z$, R1 vs non-R1", "auc_model": "AUC, full model",
    "auc_subrep_only": "AUC, shared pairs only",
}


def term_label(t):
    """Coefficient-table label; interactions with FY2025 are marked as such."""
    base = TERM.get(t, t)
    return base + " $\\times$ FY2025" if t.startswith("post_") else base


def star(p):
    return "" if pd.isna(p) else ("$^{***}$" if p < 0.001 else "$^{**}$" if p < 0.01 else "$^{*}$" if p < 0.05 else "")


def num(x, d=3):
    if pd.isna(x):
        return ""
    if abs(x) >= 100:
        return f"{x:,.0f}"
    return f"{x:.{d}f}".replace("-", "$-$")


def pval(p):
    if pd.isna(p):
        return ""
    if p >= 0.001:
        return f"{p:.3f}"
    if p <= 0:
        return "$<10^{-300}$"
    m, e = f"{p:.0e}".split("e")
    return f"${m}\\times10^{{{int(e)}}}$"


def table(name, caption, label, header, rows, align=None):
    align = align or "l" + "r" * (len(header) - 1)
    size = "\\scriptsize" if len(header) > 5 else "\\small"
    L = ["\\begin{table}[H]", "\\centering", f"\\caption{{{caption}}}", f"\\label{{{label}}}",
         size, "\\begin{adjustbox}{max width=\\linewidth}", f"\\begin{{tabular}}{{{align}}}", "\\toprule", " & ".join(header) + " \\\\", "\\midrule"]
    L += [" & ".join(str(c) for c in r) + " \\\\" if r != "MID" else "\\midrule" for r in rows]
    L += ["\\bottomrule", "\\end{tabular}", "\\end{adjustbox}", "\\end{table}"]
    with open(os.path.join(OUT, name + ".tex"), "w") as f:
        f.write("\n".join(L) + "\n")


def its_rows(df, metric_col="metric"):
    return [[METRIC.get(r[metric_col], r[metric_col]), num(r["obs_2025"]), num(r["pred_2025"]),
             num(r["t"], 2), pval(r["p"]), num(r["p_placebo"], 2)] for _, r in df.iterrows()]


ITS_HDR = ["Measure", "FY2025", "Trend prediction", "$t$", "$p$", "Placebo $p$"]


def s1_flags():
    t = pd.read_parquet(os.path.join(PROC, "award_topics.parquet"))
    act = t[t["fy"].between(2021, 2024)]
    rows = []
    for c, lab in [("dei", "DEI and broadening participation"), ("misinfo", "Misinformation"),
                   ("env_justice", "Environmental justice"), ("climate", "Climate (not used in the composite)"),
                   ("priority_sensitive", "Priority-sensitive (composite)")]:
        tab = pd.crosstab(act[c], act["terminated"]).reindex(index=[False, True], columns=[False, True], fill_value=0)
        orr, p = fisher_exact(tab.values)
        r1 = tab.loc[True, True] / max(tab.loc[True].sum(), 1)
        r0 = tab.loc[False, True] / max(tab.loc[False].sum(), 1)
        cov = tab.loc[True, True] / max(tab[True].sum(), 1)
        rows.append([lab, f"{100 * act[c].mean():.1f}", f"{100 * r1:.1f}", f"{100 * r0:.1f}", num(orr, 1), pval(p),
                     f"{100 * cov:.1f}"])
    table("S1_flags", "Validation of the topic flags against NSF's list of terminated awards, awards made in FY2021--2024. "
          "Rates in per cent; coverage is the share of terminated awards that carry the flag; Fisher exact tests.",
          "tab:s1", ["Flag", "Flagged", "Terminated if flagged", "Terminated if not", "Odds ratio", "$p$", "Coverage"], rows)
    by = t.groupby("fy")[["dei", "misinfo", "env_justice", "priority_sensitive"]].mean() * 100
    rows = [[int(fy)] + [f"{v:.1f}" for v in r] for fy, r in by.iterrows()]
    table("S2_flags_by_fy", "Share of new awards carrying each flag, by fiscal year (per cent).", "tab:s2",
          ["FY", "DEI", "Misinformation", "Environmental justice", "Priority-sensitive"], rows)


def s3_rq1():
    d = pd.read_csv(os.path.join(RES, "rq1_its.csv"))
    rows = []
    for w, lab in [("all", "All months"), ("FebSep", "February--September only")]:
        rows.append([f"\\textit{{{lab}}}", "", "", "", "", ""])
        rows += its_rows(d[d["window"] == w])
    table("S3_rq1_its", "Concentration across institutions in FY2025 against linear trends fitted on FY2013--2024 "
          "(active institutions). Placebo $p$: share of placebo years 2017--2024 with a deviation at least as large.",
          "tab:s3", ITS_HDR, rows)


def s4_rq1b():
    f = pd.read_csv(os.path.join(RES, "rq1b_fixed_pop.csv"))
    rows = []
    for pop, lab in [("academic", "Academic institutions"), ("all", "All institutions")]:
        rows.append([f"\\textit{{{lab}}}", "", "", "", "", ""])
        dd = f[f["pop"] == pop]
        rows += its_rows(pd.DataFrame([s7.its(dd, c) for c in ["funded", "gini_n", "gini_amt"]]))
    b = pd.read_csv(os.path.join(RES, "si_r1_baseline2011.csv"))
    for chk, lab in [("RQ1 metrics", "Trends from FY2011, active institutions"),
                     ("RQ1b", "Trends from FY2011, academic fixed population")]:
        rows.append([f"\\textit{{{lab}}}", "", "", "", "", ""])
        rows += its_rows(b[b["check"].str.startswith(chk)])
    table("S4_rq1_fixed", "Fixed-population concentration (institutions funded at least once in FY2013--2024, zeros "
          "included) and the main measures with trends fitted from FY2011.", "tab:s4", ITS_HDR, rows)


def models_table(df, models, name, caption, label):
    terms = [t for t in TERM if t in set(df["term"])]
    cols = [(m, o) for m in models for o in ["n", "amt"] if ((df["model"] == m) & (df["outcome"] == o)).any()]
    mlab = {"M3_FebSep": "M3 Feb--Sep"}
    hdr = ["Term"] + [f"{mlab.get(m, m)} {'awards' if o == 'n' else 'dollars'}" for m, o in cols]
    rows = []
    for t in terms:
        r = [TERM[t]]
        for m, o in cols:
            x = df[(df["model"] == m) & (df["outcome"] == o) & (df["term"] == t)]
            r.append("" if x.empty else f"{num(x['Estimate'].iloc[0])}{star(x['Pr(>|t|)'].iloc[0])} "
                                       f"({num(x['Std. Error'].iloc[0])})")
        rows.append(r)
    table(name, caption, label, hdr, rows, align="l" + "c" * len(cols))


def s5_ppml():
    d = pd.read_csv(os.path.join(RES, "rq2_models.csv"))
    models_table(d, ["M1", "M2"], "S5_ppml_a", "Poisson pseudo-maximum-likelihood models of award counts and dollars, "
                 "institution $\\times$ directorate $\\times$ FY panel, FY2013--2025, institution--directorate and "
                 "directorate--year fixed effects; interactions with FY2025; standard errors clustered by institution.",
                 "tab:s5")
    models_table(d, ["M3", "M4", "M3_FebSep"], "S6_ppml_b", "As Table~\\ref{tab:s5}, adding exposures (M3), "
                 "tier-specific linear trends (M4), and M3 on February--September awards only.", "tab:s6")


def s7_event():
    e = pd.read_csv(os.path.join(RES, "rq2_eventstudy.csv"))
    e["fy"] = e["term"].str.extract(r"y(\d{4})_").astype(int)
    e["g"] = e["term"].str.extract(r"_(R2|OTH)$")
    rows = []
    for fy in sorted(e["fy"].unique()):
        r = [fy]
        for o in ["n", "amt"]:
            for g in ["R2", "OTH"]:
                x = e[(e["fy"] == fy) & (e["g"] == g) & (e["outcome"] == o)].iloc[0]
                r.append(f"{num(x['Estimate'])}{star(x['Pr(>|t|)'])} ({num(x['Std. Error'])})")
        rows.append(r)
    table("S7_event_study", "Event study relative to R1 universities, reference FY2024 (Poisson pseudo-maximum likelihood, "
          "fixed effects as in Table~\\ref{tab:s5}).", "tab:s7",
          ["FY", "R2 awards", "Other ac. awards", "R2 dollars", "Other ac. dollars"], rows, align="lcccc")


def coef_table(name, caption, label, groups):
    hdr = ["Term"] + [g for g, _ in groups]
    terms = []
    for _, d in groups:
        terms += [t for t in d["term"] if t not in terms]
    rows = []
    for t in terms:
        r = [term_label(t)]
        for _, d in groups:
            x = d[d["term"] == t]
            r.append("" if x.empty else f"{num(x['coef'].iloc[0])}{star(x['p'].iloc[0])} ({num(x['se'].iloc[0])})")
        rows.append(r)
    table(name, caption, label, hdr, rows, align="l" + "c" * len(groups))


def s8_rq3():
    w = pd.read_csv(os.path.join(RES, "si_r2_windows.csv"))
    rh = [("3 years", w[(w["window"] == 3) & (w["model"] == "RQ3a RHEM")]),
          ("5 years", pd.read_csv(os.path.join(RES, "rq3_rhem.csv"))),
          ("7 years", w[(w["window"] == 7) & (w["model"] == "RQ3a RHEM")])]
    coef_table("S8_rhem", "Relational hyperevent model (conditional logit; each funded multi-institution project of "
               "FY2016--2025 against ten size-matched random sets), by history window.", "tab:s8",
               rh)
    lp = [("3 years", w[(w["window"] == 3) & (w["model"] == "RQ3b LPM")]),
          ("5 years", pd.read_csv(os.path.join(RES, "rq3_inst_logit.csv"))),
          ("7 years", w[(w["window"] == 7) & (w["model"] == "RQ3b LPM")])]
    coef_table("S9_lpm", "Linear probability model of being funded among institutions active in the history window, "
               "FY2017--2025, fiscal-year fixed effects, standard errors clustered by institution.", "tab:s9", lp)


def s10_rq4():
    d = pd.read_csv(os.path.join(RES, "rq4_by_fy.csv"))
    rows = [[int(r["fy"]), int(r["n_edges"]), num(r["r_tier"]), num(r["null_mean_tier"]), num(r["z_tier"], 1),
             num(r["r_R1"]), num(r["z_R1"], 1), f"{100 * r['cross_tier_share']:.1f}"] for _, r in d.iterrows()]
    table("S10_assort", "Tier assortativity of the collaboration hypergraph by fiscal year, with the mean of 100 "
          "curveball randomizations and the resulting $z$-scores; cross-tier share in per cent.", "tab:s10",
          ["FY", "Hyperedges", "$r$ (4 tiers)", "Null mean", "$z$", "$r$ (R1 vs non-R1)", "$z$", "Cross-tier"], rows)
    i = pd.read_csv(os.path.join(RES, "rq4_its.csv"))
    a = pd.read_csv(os.path.join(RES, "si_r3_hyperlink_auc.csv"))
    ai = pd.DataFrame([s7.its(a, c, y0=2017) for c in ["auc_model", "auc_subrep_only"]])
    table("S11_its_rq4_auc", "FY2025 against trends: tier assortativity (trend FY2013--2024) and predictive accuracy "
          "of the hyperevent model fitted on year $t-1$ and evaluated on year $t$ (trend FY2017--2024).", "tab:s11",
          ITS_HDR, its_rows(i) + its_rows(ai))


def s12_topics():
    tp = pd.read_csv(os.path.join(PROC, "topics.csv"))
    rows = [[int(r["topic"]), ", ".join(r["top_terms"].split(", ")[:7]).replace("_", " ").replace("&", "\\&"),
             int(r["n_awards"]),
             f"{100 * r['share_priority_sensitive']:.1f}"] for _, r in tp.iterrows()]
    table("S12_topics", "Topics of the non-negative matrix factorization (40 components): leading terms, awards whose "
          "dominant topic it is, and share of priority-sensitive awards (per cent).", "tab:s12",
          ["Topic", "Leading terms", "Awards", "Priority-sensitive"], rows, align="rlrr")


def main():
    os.makedirs(OUT, exist_ok=True)
    s1_flags()
    s3_rq1()
    s4_rq1b()
    s5_ppml()
    s7_event()
    s8_rq3()
    s10_rq4()
    s12_topics()
    print("written:", sorted(os.listdir(OUT)))


if __name__ == "__main__":
    main()
