#!/usr/bin/env python3
"""Step 8c (revised). Supplementary tables as LaTeX in manuscript/si_tables/."""
import os

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact

RES = os.path.join("data", "results")
PROC = os.path.join("data", "processed")
OUT = os.path.join("manuscript", "si_tables")


def pval(p):
    if pd.isna(p):
        return ""
    if p < 1e-300:
        return r"$<10^{-300}$"
    if p < 0.001:
        m, e = f"{p:.1e}".split("e")
        return rf"${m}\times10^{{{int(e)}}}$"
    return f"{p:.3f}"


def num(x, d=3):
    if pd.isna(x):
        return ""
    return f"{x:,.{d}f}".replace("-", "$-$")


def table(name, label, caption, header, rows, align):
    body = "\n".join(" & ".join(r) + r" \\" for r in rows)
    tex = (rf"""\begin{{table}}[H]
\centering
\caption{{{caption}}}
\label{{tab:{label}}}
\small
\begin{{adjustbox}}{{max width=\linewidth, max totalheight=0.82\textheight}}
\begin{{tabular}}{{{align}}}
\toprule
{header} \\
\midrule
{body}
\bottomrule
\end{{tabular}}
\end{{adjustbox}}
\end{{table}}
""")
    with open(os.path.join(OUT, name + ".tex"), "w") as f:
        f.write(tex)


TERM = {"R2": "R2", "OTH": "Other academic", "NONAC": "Non-academic", "msi": "Minority-serving",
        "epscor": "EPSCoR", "z_ps_share": "Priority-sensitive share", "z_term_rate": "Termination exposure",
        "z_topic_exp": "Topic exposure", "lstrong": "Strong-tie partners (log)",
        "ldistinct": "Distinct partners (log)", "lprior": "Prior awards (log)",
        "pexp": "Volume-expected probability"}


def lab(t):
    for yr in ["25", "26"]:
        if t.startswith(f"p{yr}_"):
            return f"{TERM.get(t[4:], t[4:].replace('_', ' '))} $\\times$ FY20{yr}"
    if t.startswith("trend_"):
        return f"Linear trend $\\times$ {TERM.get(t[6:], t[6:])}"
    return TERM.get(t, t.replace("_", " "))


def s1_s2():
    a = pd.read_parquet(os.path.join(PROC, "awards_analysis.parquet"), columns=["id", "date", "startDate", "expDate"])
    t = pd.read_parquet(os.path.join(PROC, "award_topics.parquet"))
    a["id"] = a["id"].astype(str).str.zfill(7)
    t["id"] = t["id"].astype(str).str.zfill(7)
    d = t.merge(a, on="id")
    sd = pd.to_datetime(d["startDate"]).fillna(pd.to_datetime(d["date"]))
    act = d[(sd <= "2025-05-31") & (pd.to_datetime(d["expDate"]) >= "2025-04-01")]
    rows = []
    for c, nm in [("dei", "DEI ($\\geq$2 concepts)"), ("misinfo", "Misinformation"),
                  ("env_justice", "Environmental justice"), ("climate", "Climate (not used)"),
                  ("priority_sensitive", "Priority-sensitive")]:
        tab = pd.crosstab(act[c], act["terminated"]).reindex(index=[False, True], columns=[False, True], fill_value=0)
        orr, p = fisher_exact(tab.values)
        r1 = tab.loc[True, True] / tab.loc[True].sum()
        r0 = tab.loc[False, True] / tab.loc[False].sum()
        cov = tab.loc[True, True] / tab[True].sum()
        rows.append([nm, f"{int(tab.loc[True].sum()):,}", f"{100 * r1:.1f}\\%", f"{100 * r0:.1f}\\%",
                     num(orr, 1), pval(p), f"{100 * cov:.1f}\\%"])
    table("S1_flags", "s1", f"Keyword flags and NSF terminations among the {len(act):,} awards active in April--May 2025 "
          f"({int(act['terminated'].sum()):,} terminated). Termination rates of flagged and unflagged awards, odds ratio, "
          "Fisher exact test, and the share of terminated awards that carry the flag.",
          "Flag & Flagged awards & Terminated, flagged & Terminated, other & Odds ratio & $p$ & Coverage", rows, "lrrrrrr")
    g = t.groupby("fy")[["dei", "misinfo", "env_justice", "climate", "priority_sensitive"]].mean()
    rows = [[str(int(fy))] + [f"{100 * v:.1f}" for v in r] for fy, r in g.iterrows()]
    table("S2_flags_by_fy", "s2", "Share of new awards (\\%) carrying each keyword flag, by fiscal year.",
          "FY & DEI & Misinformation & Env.\\ justice & Climate & Priority-sensitive", rows, "lrrrrr")


def s3_s4():
    it = pd.read_csv(os.path.join(RES, "A_its.csv"))
    names = {"active_inst": "Institutions with a new award", "active_acad": "Academic institutions",
             "active_R2": "R2 institutions", "active_oth": "Other academic institutions",
             "active_nonac": "Non-academic organizations", "gini_amt": "Gini, dollars (recipients)",
             "gini_n": "Gini, awards (recipients)", "top10_amt": "Top-10 share, dollars",
             "top50_amt": "Top-50 share, dollars", "top10_n": "Top-10 share, awards", "top50_n": "Top-50 share, awards",
             "fixed_top50_n": "Fixed pre-2025 top 50, awards", "fixed_top50_amt": "Fixed pre-2025 top 50, dollars"}
    rows = []
    for c, nm in names.items():
        for yr in [2025, 2026]:
            r = it[(it["set"] == "by_fy") & (it["metric"] == c) & (it["year"] == yr)].iloc[0]
            d = 0 if c.startswith("active") else 3
            rows.append([nm if yr == 2025 else "", str(yr), num(r["obs"], d), num(r["pred"], d), num(r["t"], 2),
                         pval(r["p"]), num(r["p_placebo"], 2)])
    table("S3_its", "s3", "Interrupted time series for participation and concentration among recipients: linear trend "
          "fitted on FY2013--2024, observed and predicted values in FY2025 and FY2026, $t$ statistic of the "
          "prediction error and its $p$ value, and the placebo rank $p=(1+\\#\\{|t_s|\\geq|t|\\})/9$ over the eight "
          "placebo years 2017--2024 (each predicted from the years before it). Fixed top 50: the 50 institutions "
          "with most awards in FY2021--2024.",
          "Measure & FY & Observed & Predicted & $t$ & $p$ & Placebo $p$", rows, "llrrrrr")
    rows = []
    for st, nm in [("fixed_pop_academic", "Fixed population, academic"), ("fixed_pop_all", "Fixed population, all")]:
        for c, cn in [("funded", "funded"), ("gini_n", "Gini, awards"), ("gini_amt", "Gini, dollars")]:
            for yr in [2025, 2026]:
                r = it[(it["set"] == st) & (it["metric"] == c) & (it["year"] == yr)].iloc[0]
                rows.append([f"{nm}, {cn}" if yr == 2025 else "", str(yr), num(r["obs"], 0 if c == "funded" else 3),
                             num(r["pred"], 0 if c == "funded" else 3), num(r["t"], 2), pval(r["p"]),
                             num(r["p_placebo"], 2)])
    for st, nm in [("rolling_academic", "Academic"), ("rolling_R2", "R2"), ("rolling_other academic", "Other academic"),
                   ("rolling_non-academic", "Non-academic")]:
        for yr in [2025, 2026]:
            r = it[(it["set"] == st) & (it["year"] == yr)].iloc[0]
            rows.append([f"Share funded, {nm}" if yr == 2025 else "", str(yr), num(r["obs"]), num(r["pred"]),
                         num(r["t"], 2), pval(r["p"]), num(r["p_placebo"], 2)])
    table("S4_fixed_rolling", "s4", "Fixed populations (every institution with an award in FY2013--2024, zeros "
          "included) and rolling risk sets (share of institutions with an award in $t-5,\\dots,t-1$ that receive "
          "one in $t$; trend on 2016--2024, five placebo years). Notation as in Table~\\ref{tab:s3}.",
          "Measure & FY & Observed & Predicted & $t$ & $p$ & Placebo $p$", rows, "llrrrrr")


def s5_decomp():
    d = pd.read_csv(os.path.join(RES, "A_decomposition.csv"))
    rows = []
    for _, r in d.iterrows():
        rows.append([str(r["year"]), "All" if pd.isna(r["tier"]) else str(r["tier"]).replace("other", "Other").replace("non", "Non"),
                     f"{int(r['total_change']):,}", f"{int(r['continuing_change']):,}", f"{int(r['exits_lost']):,}",
                     f"{int(r['entrants_gained']):,}", f"{int(r['n_continuing'])}", f"{int(r['n_exits'])}",
                     f"{int(r['n_entrants'])}"])
    table("S5_decomposition", "s5", "Change in the number of new awards relative to FY2024, decomposed into the change "
          "at institutions with awards in both years (continuing), the awards of FY2024 recipients without a new award "
          "in the later year (exits) and the awards of recipients without one in FY2024 (entrants).",
          "FY & Tier & Total & Continuing & Exits & Entrants & $N$ continuing & $N$ exits & $N$ entrants",
          rows, "llrrrrrrr")


def s6_bench():
    b = pd.read_csv(os.path.join(RES, "B_benchmark_compare.csv"))
    rows = []
    for g in ["academic", "R2", "other academic", "non-academic"]:
        for k, kn in [("p_dir", "directorate"), ("p_uni", "uniform")]:
            for yr in [2025, 2026]:
                r = b[(b["group"] == g) & (b["bench"] == k) & (b["year"] == yr)].iloc[0]
                rows.append([g.capitalize() if (k == "p_dir" and yr == 2025) else "", kn if yr == 2025 else "", str(yr),
                             f"{int(r['obs'])}", num(r["exp_raw"], 1), num(r["exp_calibrated"], 1),
                             f"{100 * r['shortfall_rel']:.1f}\\%".replace("-", "$-$"), num(r["z_vs_pre"], 2),
                             pval(r["p_t"]), num(r["rank_p"], 2)])
    table("S6_benchmark", "s6", "Volume-conditioned benchmark. Expected funded institutions under "
          "$P_{it}=1-\\exp(-\\sum_d q_{dt}\\lambda_{id})$, where $\\lambda_{id}$ is institution $i$'s mean number of "
          "awards per year in directorate $d$ over $t-4,\\dots,t-1$ and $q_{dt}$ the ratio of directorate $d$'s awards "
          "in $t$ to its mean over the same years (uniform: one factor for all directorates). Calibrated expectation "
          "multiplies by the mean observed/expected ratio of 2015--2024; excess is the relative gap from it, $z$ the "
          "standardized log ratio against 2015--2024, with $t$-based and rank $p$ values. R1 universities, funded in every year, "
          "have no row of their own but are included in the academic total.",
          "Group & Benchmark & FY & Observed & Expected & Calibrated & Excess & $z$ & $p$ & Rank $p$", rows,
          "lllrrrrrrr")


def ppml_tab(name, label, caption, models, outcome):
    d = pd.read_csv(os.path.join(RES, "D_ppml.csv"))
    d = d[d["outcome"] == outcome]
    terms = [t for t in d["term"].unique() if t.startswith("p25") or t.startswith("p26") or t.startswith("trend")]
    order = sorted(terms, key=lambda t: (t.startswith("trend"), t[:3], list(TERM).index(t[4:]) if t[4:] in TERM else 99))
    rows = []
    for t in order:
        row = [lab(t)]
        for m in models:
            r = d[(d["model"] == m) & (d["term"] == t)]
            if r.empty:
                row.append("")
            else:
                r = r.iloc[0]
                star = "^{***}" if r["Pr(>|t|)"] < 0.001 else "^{**}" if r["Pr(>|t|)"] < 0.01 else "^{*}" if r["Pr(>|t|)"] < 0.05 else ""
                row.append(f"${r['Estimate']:.3f}{star}$ ({r['Std. Error']:.3f})".replace("-", "-"))
        rows.append(row)
    nobs = [str(int(d[d["model"] == m]["nobs"].iloc[0])) for m in models]
    rows.append(["Observations"] + [f"{int(n):,}" for n in nobs])
    table(name, label, caption, " & ".join(["Term"] + [m.replace("_", " ") for m in models]), rows, "l" + "c" * len(models))


def s10_es():
    es = pd.read_csv(os.path.join(RES, "D_eventstudy.csv"))
    rows = []
    for y in sorted(es["term"].str.extract(r"y(\d{4})")[0].astype(int).unique()):
        row = [str(y)]
        for o in ["n", "amt"]:
            for g in ["R2", "OTH"]:
                r = es[(es["outcome"] == o) & (es["term"] == f"y{y}_{g}")].iloc[0]
                row.append(f"{r['Estimate']:.3f} ({r['Std. Error']:.3f})".replace("-", "$-$"))
        rows.append(row)
    table("S10_event_study", "s10", "Event study (PPML, institution--directorate and directorate--year fixed effects, "
          "reference FY2024, standard errors clustered by institution in parentheses).",
          "FY & Awards, R2 & Awards, other academic & Dollars, R2 & Dollars, other academic", rows, "lcccc")


def s11_lpm():
    c = pd.read_csv(os.path.join(RES, "C_lpm.csv"))
    models = ["C1_basic", "C2_flexible", "C3_instFE", "C4_nonR1"]
    terms = ["lstrong", "ldistinct", "lprior", "pexp", "R2", "OTH", "NONAC", "epscor", "msi"]
    rows = []
    for t in [x for yr in ["", "p25_", "p26_"] for x in [yr + y for y in terms]]:
        row = [lab(t)]
        any_ = False
        for m in models:
            r = c[(c["model"] == m) & (c["term"] == t)]
            if r.empty:
                row.append("")
            else:
                any_ = True
                r = r.iloc[0]
                star = "^{***}" if r["Pr(>|t|)"] < 0.001 else "^{**}" if r["Pr(>|t|)"] < 0.01 else "^{*}" if r["Pr(>|t|)"] < 0.05 else ""
                row.append(f"${r['Estimate']:.3f}{star}$ ({r['Std. Error']:.3f})")
        if any_:
            rows.append(row)
    rows.append(["Institution-years"] + [f"{int(c[c['model'] == m]['nobs'].iloc[0]):,}" for m in models])
    table("S11_lpm", "s11", "Linear probability models of receiving a new award in year $t$ among institutions with an "
          "award in $t-5,\\dots,t-1$, FY2016--2026, fiscal-year fixed effects, standard errors clustered by "
          "institution. C1: basic specification. C2: adds a cubic in log prior awards, years with an award, years "
          "since the last award, the volume-expected probability $P_{it}$, the collaborative share of awards, the "
          "number of divisions and directorate shares. C3: C2 with institution fixed effects. C4: C2 without R1 "
          "institutions. Main effects absorbed by institution fixed effects are blank.",
          "Term & C1 & C2 & C3 & C4", rows, "lcccc")
    n = pd.read_csv(os.path.join(RES, "C_net_slopes.csv"))
    rows = []
    for m in models:
        for t in ["lstrong", "ldistinct"]:
            for yr in [2025, 2026]:
                r = n[(n["model"] == m) & (n["term"] == t) & (n["year"] == yr)]
                if r.empty or pd.isna(r.iloc[0]["net"]):
                    continue
                r = r.iloc[0]
                rows.append([m.replace("_", " "), TERM[t], str(yr), num(r["net"]), num(r["se"]), pval(r["p"])])
    table("S12_net", "s12", "Net slopes in FY2025 and FY2026 (main effect plus interaction) with standard errors from "
          "the clustered covariance matrix.", "Model & Term & FY & Net slope & s.e. & $p$", rows, "lllrrr")


def s13_reentry():
    g = pd.read_csv(os.path.join(RES, "G_reentry.csv"))
    rows = []
    for fy, d in g.groupby("fy"):
        row = [str(fy)]
        for grp in ["academic", "R2", "other academic", "non-academic"]:
            r = d[d["group"] == grp].iloc[0]
            row.append(f"{int(r['returned'])}/{int(r['absent_prev'])} ({100 * r['return_rate']:.0f}\\%)")
        rows.append(row)
    table("S13_reentry", "s13", "Return after a year without a new award: institutions with a new award in $t-2$ but "
          "not in $t-1$, and the number (share) of them with a new award in $t$.",
          "FY $t$ & Academic & R2 & Other academic & Non-academic", rows, "lcccc")


def s14_rhem():
    e = pd.read_csv(os.path.join(RES, "E_rhem.csv"))
    rows = []
    terms = [t for t in e["term"].unique()]
    for t in terms:
        row = [lab(t).replace("subrep", "Share of pairs with prior joint project").replace("act", "Mean log activity")
               .replace("same tier", "Single tier").replace("has R1", "Includes R1")
               .replace("share epscor", "EPSCoR share").replace("share msi", "MSI share")]
        for s in ["uniform", "matched"]:
            r = e[(e["scheme"] == s) & (e["term"] == t)].iloc[0]
            row.append(f"{r['coef']:.3f} ({r['se']:.3f})".replace("-", "$-$") + (f" [{pval(r['p'])}]"))
        rows.append(row)
    a = pd.read_csv(os.path.join(RES, "E_auc.csv")).pivot(index="fy", columns="scheme", values="auc")
    rows.append(["Hyperevents"] + [f"{int(e[e['scheme'] == s]['n_events'].iloc[0]):,}" for s in ["uniform", "matched"]])
    for fy, r in a.iterrows():
        rows.append([f"Out-of-year AUC, FY{fy}", num(r["uniform"]), num(r["matched"])])
    table("S14_rhem", "s14", "Simpler relational hyperevent specification, for comparison with Supplementary Table~\\ref{tab:s27} (conditional logit without a sampling correction, all funded multi-institution "
          "project, FY2016--2026, ten controls each). Uniform: random sets of the same size from institutions with "
          "an award in the five preceding years. Matched: sets drawn from institutions active in the project's "
          "directorate, with probability proportional to their recent awards. Model-based standard errors in "
          "parentheses, $p$ values in brackets. AUC: model fitted on earlier years, scored on the given year.",
          "Term & Uniform controls & Matched controls", rows, "lcc")


def s15_mixing():
    f = pd.read_csv(os.path.join(RES, "F_mixing.csv"))
    rows = [[str(int(r["fy"])), f"{int(r['n_edges']):,}", num(r["share_projects_spanning_tiers"]),
             num(r["cross_weight_participant"]), num(r["r_participant"]), num(r["z_participant"], 1),
             num(r["r_project"]), num(r["z_project"], 1)] for _, r in f.iterrows()]
    table("S15_mixing", "s15", "Tier mixing of funded multi-institution collaborations by fiscal year: share of "
          "projects whose members span more than one tier, share of participant-weighted pair weight between "
          "tiers, weighted categorical assortativity $r$ under participant weighting ($1/(k-1)$ per pair) and "
          "project weighting ($2/[k(k-1)]$ per pair), and $z$ scores against 100 curveball randomizations.",
          "FY & Projects & Spanning tiers & Cross-tier weight & $r$ (participant) & $z$ & $r$ (project) & $z$",
          rows, "lrrrrrrr")


def s16_sens():
    s = pd.read_csv(os.path.join(RES, "sensitivity_table.csv"))
    qn = {"excess_other academic_2025": "Excess shortfall, other academic, FY2025",
          "excess_other academic_2026": "Excess shortfall, other academic, FY2026",
          "excess_R2_2025": "Excess shortfall, R2, FY2025", "excess_R2_2026": "Excess shortfall, R2, FY2026",
          "C2_flexible_strong_25": "Strong ties $\\times$ FY2025 (C2)", "C2_flexible_strong_26": "Strong ties $\\times$ FY2026 (C2)",
          "C3_instFE_strong_25": "Strong ties $\\times$ FY2025 (C3)", "C3_instFE_strong_26": "Strong ties $\\times$ FY2026 (C3)",
          "M3_p25_OTH": "Other academic $\\times$ FY2025 (M3)", "M4_p25_OTH": "Other academic $\\times$ FY2025 (M4)",
          "M3_p26_OTH": "Other academic $\\times$ FY2026 (M3)", "M3_p25_epscor": "EPSCoR $\\times$ FY2025 (M3)",
          "M3_p25_z_term_rate": "Termination exposure $\\times$ FY2025 (M3)"}
    runs = list(dict.fromkeys(s["run"]))
    rows = []
    for q, nm in qn.items():
        row = [nm]
        for r in runs:
            x = s[(s["run"] == r) & (s["quantity"] == q)].iloc[0]
            row.append(f"{x['estimate']:.3f} [{pval(x['p'])}]".replace("-", "$-$", 1) if x["estimate"] < 0 else f"{x['estimate']:.3f} [{pval(x['p'])}]")
        rows.append(row)
    table("S16_sensitivity", "s16", "Key estimates under alternative constructions ($p$ values in brackets): (a) transfers "
          "by the earlier 600-character rule; (b) no transfers removed; (c) strict institution mapping; (d) EPSCoR "
          "programme awards removed; (e) three-year and (f) seven-year history windows. Strict mapping drops organizations matched to "
          "IPEDS through the largest-campus or fuzzy rules or classified as academic by name alone. EPSCoR "
          "programme awards removed: all awards whose funding programme names EPSCoR. History windows apply "
          "to the persistence models; the other quantities do not depend on them.",
          " & ".join(["Quantity", "Main", "(a)", "(b)", "(c)", "(d)", "(e)", "(f)"]), rows, "l" + "c" * len(runs))


def s17_topics():
    t = pd.read_csv(os.path.join(PROC, "topics.csv"))
    rows = [[str(int(r["topic"])), ", ".join(r["top_terms"].split(", ")[:7]), f"{int(r['n_awards']):,}",
             num(r["share_priority_sensitive"])] for _, r in t.iterrows()]
    table("S17_topics", "s17", "NMF topics (40 components, fitted on FY2011--2024 titles and abstracts and applied to all "
          "awards): first seven terms, number of awards with the topic as dominant topic, share priority-sensitive.",
          "Topic & Top terms & Awards & Priority-sensitive", rows, "rp{9.5cm}rr")


def main():
    os.makedirs(OUT, exist_ok=True)
    for f in os.listdir(OUT):
        os.remove(os.path.join(OUT, f))
    s1_s2()
    s3_s4()
    s5_decomp()
    s6_bench()
    ppml_tab("S7_ppml_n", "s7", "PPML models of award counts in an institution~$\\times$~directorate~$\\times$~FY panel "
             "of academic institutions, FY2013--2026, with institution--directorate and directorate--year fixed effects; "
             "interactions with FY2025 and FY2026, reference R1; exposures standardized; standard errors clustered by "
             "institution in parentheses. M4 adds tier-specific linear trends.", ["M1", "M2", "M3", "M4"], "n")
    ppml_tab("S8_ppml_amt", "s8", "PPML models of award dollars; otherwise as Table~\\ref{tab:s7}.",
             ["M1", "M2", "M3", "M4"], "amt")
    ppml_tab("S9_ppml_rob", "s9", "Robustness of the award-count models: awards dated February--September only (FebSep), "
             "and tier-specific trends fitted on panels starting in FY2016 or FY2019.",
             ["M3_FebSep", "M4_FebSep", "M4_from2016", "M4_from2019"], "n")
    s10_es()
    s11_lpm()
    s13_reentry()
    s14_rhem()
    s15_mixing()
    s16_sens()
    s17_topics()
    print(sorted(os.listdir(OUT)))


if __name__ == "__main__":
    main()
