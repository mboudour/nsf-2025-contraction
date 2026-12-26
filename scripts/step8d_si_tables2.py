#!/usr/bin/env python3
"""Step 8d. Supplementary tables for the analyses of Step 6b (data/results2)."""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from step8c_si_tables import num, pval, table  # noqa: E402

R2 = os.path.join("data", "results2")
R3 = os.path.join("data", "results3")
OUT = os.path.join("manuscript", "si_tables")
GN = {"academic": "Academic", "R2": "R2", "other academic": "Other academic", "non-academic": "Non-academic"}
BN = {"dir_poisson": "Directorate, Poisson", "dir_multinomial": "Directorate, multinomial",
      "div_poisson": "Division, Poisson", "prog_poisson": "Programme, Poisson", "project_mc": "Projects resampled"}
DN = {"rolling": "Rolling base", "frozen_h1": "Frozen base, 1 yr", "frozen_h2": "Frozen base, 2 yr"}
TN = {"lstrong": "Strong-tie partners (log)", "ldistinct": "Distinct partners (log)",
      "lnonrec": "Non-recurring partners (log)", "conc": "Share with main partner", "R2": "R2",
      "OTH": "Other academic", "NONAC": "Non-academic", "epscor": "EPSCoR", "msi": "Minority-serving",
      "z_term_rate": "Termination exposure", "z_topic_exp": "Topic exposure", "z_ps_share": "Priority-sensitive share"}
pct = lambda x: f"{100 * x:.1f}\\%".replace("-", "$-$")


def s18():
    c = pd.read_csv(os.path.join(R2, "H_benchmarks_compare.csv"))
    nc = pd.read_csv(os.path.join(R2, "H_noclosed_compare.csv")).assign(design="rolling", bench="noclosed")
    c = pd.concat([c, nc], ignore_index=True)
    BN2 = dict(BN, noclosed="Directorate, programmes without FY2026 awards removed")
    rows = []
    for (dsg, b), d in c.groupby(["design", "bench"], sort=False):
        for g in ["R2", "other academic", "academic"]:
            for _, r in d[d["group"] == g].sort_values("year").iterrows():
                rows.append([DN[dsg], BN2[b], GN[g], str(r["year"]), str(int(r["obs"])), num(r["exp_cal"], 1),
                             pct(r["excess"]), num(r["z"], 2), str(int(r["df"])), pval(r["p_t"]), num(r["p_rank"], 2)])
    table("S18_benchmarks", "s18", "Volume benchmarks. Rolling base: institution shares from $t-4,\\dots,t-1$. Frozen "
          "base: shares from FY2021--2024 for both FY2025 (one year ahead) and FY2026 (two years ahead), calibrated "
          "on historical windows with the same horizon. Poisson: $P_{it}=1-\\exp(-\\sum_u q_{ut}\\lambda_{iu})$ over "
          "directorates, divisions or programmes $u$ (awards in units absent from the base are spread over the "
          "directorate). The frozen base defines its population by awards in FY2021--2024 rather than in the four years before each outcome, so its observed counts differ slightly from the rolling ones. Multinomial: $P_{it}=1-\\prod_d(1-p_{id})^{N_{dt}}$. Projects resampled: in each "
          "directorate, as many base-period projects as it funded in $t$ are drawn with replacement, keeping the "
          "membership of collaborative projects (100 draws). Calibrated expectation: expectation times the mean "
          "observed/expected ratio of the historical years; $z$: standardized log ratio; $p$: two-sided predictive "
          "$t$ test with $z/\\sqrt{1+1/n}$ and $n-1$ degrees of freedom; rank $p$: $(1+\\#\\{|z_s|\\ge|z|\\})/(n+1)$.",
          "Base & Benchmark & Group & FY & Obs. & Calibrated exp. & Excess & $z$ & df & $p$ & Rank $p$",
          rows, "lllrrrrrrrr")


def s19():
    f = pd.read_csv(os.path.join(R2, "H_by_frequency.csv"))
    fc = pd.read_csv(os.path.join(R2, "H_by_frequency_compare.csv"))
    f["ratio"] = f["obs"] / f["exp"]
    w = f.pivot(index="fy", columns="freq", values="ratio")[["1", "2-3", "4-9", "10+"]]
    rows = [[str(fy)] + [num(v) for v in r] for fy, r in w.iterrows()]
    for _, r in fc.iterrows():
        pass
    ex = fc.pivot(index="year", columns="freq", values="excess")[["1", "2-3", "4-9", "10+"]]
    pv = fc.pivot(index="year", columns="freq", values="p_t")[["1", "2-3", "4-9", "10+"]]
    for yr in [2025, 2026]:
        rows.append([f"Excess {yr}"] + [f"{pct(ex.loc[yr, k])} [{pval(pv.loc[yr, k])}]" for k in ex.columns])
    st = pd.read_csv(os.path.join(R2, "H_stress_summary.csv"))
    m = st.groupby("group")[["ratio_actual", "ratio_thinned"]].mean()
    table("S19_frequency_stress", "s19", "Calibration of the directorate benchmark by prior award frequency (R2 and other "
          "academic institutions grouped by their number of awards in $t-4,\\dots,t-1$): observed/expected ratio by "
          "year, and FY2025 and FY2026 excess relative to each group's own calibration ($p$ in brackets). Stress "
          f"test: thinning each FY2016--2024 year's projects within directorates to the FY2026 contraction factors "
          f"(30 draws per year) gives mean observed/expected ratios of {m.loc['other academic', 'ratio_thinned']:.3f} "
          f"for other academic institutions (actual volume {m.loc['other academic', 'ratio_actual']:.3f}), "
          f"{m.loc['R2', 'ratio_thinned']:.3f} for R2 ({m.loc['R2', 'ratio_actual']:.3f}) and "
          f"{m.loc['academic', 'ratio_thinned']:.3f} for all academic institutions ({m.loc['academic', 'ratio_actual']:.3f}).",
          "FY & 1 award & 2--3 & 4--9 & 10+", rows, "lrrrr")


def s20():
    d = pd.read_csv(os.path.join(R2, "I_reentry_benchmark.csv"))
    c = pd.read_csv(os.path.join(R2, "I_reentry_compare.csv"))
    rows = []
    for g in ["academic", "other academic"]:
        for _, r in d[d["group"] == g].iterrows():
            rows.append([GN[g], str(r["fy"]), str(int(r["n"])), str(int(r["obs"])), num(r["exp"], 1),
                         num(r["obs"] / r["exp"])])
    for _, r in c[c["group"].isin(["academic", "other academic"])].iterrows():
        rows.append([GN[r["group"]], f"Excess {r['year']}", "", str(int(r["obs"])), num(r["exp_cal"], 1),
                     f"{pct(r['excess'])} [{pval(r['p_t'])}]"])
    table("S20_reentry_benchmark", "s20", "Return after a year without a new award, against the volume benchmark: "
          "institutions with a new award in $t-2$ but not $t-1$, observed returns in $t$, expected returns "
          "$\\sum P_{it}$ (rolling directorate benchmark) and their ratio; last rows give the calibrated excess and "
          "predictive $p$ value.", "Group & FY & $N$ & Returned & Expected & Ratio", rows, "llrrrr")


def s21():
    c = pd.read_csv(os.path.join(R2, "J_frozen_contrasts.csv"))
    k = pd.read_csv(os.path.join(R2, "K_rolling_contrasts.csv"))
    MN = {"J1_frozen": "Frozen, flexible", "J2_frozen_instFE": "Frozen, inst.\\ FE", "J3_frozen_nonR1": "Frozen, non-R1",
          "J4_frozen_academic": "Frozen, academic", "J5_recurring_nonrec": "Frozen, recurring/non-rec.",
          "J8_state_cluster": "Frozen, state clusters", "C2_rolling": "Rolling, flexible",
          "C3_rolling_instFE": "Rolling, inst.\\ FE", "C2_rolling_state": "Rolling, state clusters",
          "J6_route_prior": "Frozen, award with prior partner", "J7_route_other": "Frozen, other award"}
    nd = pd.read_csv(os.path.join(R3, "N_routes_nondisjoint.csv"))
    nd = nd[nd["model"].isin(["any_prior_flexible", "any_noprior_flexible", "any_prior_instFE", "any_noprior_instFE"])]
    MN.update({"any_prior_flexible": "Frozen, any award with prior partner", "any_noprior_flexible": "Frozen, any award without prior partner",
               "any_prior_instFE": "Frozen FE, any award with prior partner", "any_noprior_instFE": "Frozen FE, any award without prior partner"})
    c = c[~c["model"].isin(["J6_route_prior", "J7_route_other"])]
    rows = []
    for d in [c, nd, k]:
        for _, r in d.iterrows():
            if r["term"] not in ("lstrong", "ldistinct", "lnonrec", "conc", "OTH", "R2", "epscor"):
                continue
            rows.append([MN.get(r["model"], r["model"]), TN[r["term"]],
                         f"{r['b25']:.3f} ({r['se25']:.3f})".replace("-", "$-$"),
                         f"{r['b26']:.3f} ({r['se26']:.3f})".replace("-", "$-$"),
                         f"{r['diff']:.3f} ({r['se_diff']:.3f})".replace("-", "$-$"), pval(r["p_diff"]),
                         "" if pd.isna(r["net26"]) else f"{r['net26']:.3f} ({r['se_net26']:.3f})".replace("-", "$-$")])
    table("S21_contrasts", "s21", "FY2025 and FY2026 interactions in the persistence models, their difference with "
          "a standard error from the full covariance matrix (Wald test), and the net FY2026 slope (main effect, "
          "horizon term and interaction). Frozen: networks and controls measured on FY2020--2024 for both "
          "contraction years and on the corresponding five-year windows for historical rows (outcomes one and "
          "two years ahead, FY2016--2024). Rolling: five-year windows ending the year before the outcome. Route "
          "models replace the outcome with two indicators that can both equal one: any new award in a project that "
          "includes a partner from the base window, and any new award in a project that includes none (in FY2026, 216 "
          "and 698 of the 716 funded institutions, 198 both). Rolling rows are estimated jointly with all interacted "
          "terms; with institution fixed effects they differ from Supplementary Table~\\ref{tab:s11} by at most 0.006. "
          "Standard errors clustered by institution unless stated.",
          "Model & Term & $\\times$FY2025 & $\\times$FY2026 & Difference & $p$ & Net FY2026", rows, "llccccc")


def s22():
    y = pd.read_csv(os.path.join(R2, "L_year_slopes_full.csv"))
    z = pd.read_csv(os.path.join(R2, "L_year_slopes_placebo.csv"))
    y = y[y["term"] == "lstrong"]
    w = y.pivot(index="fy", columns="design", values="est")
    s = y.pivot(index="fy", columns="design", values="se")
    cols = ["rolling", "rolling_instFE", "frozen_h1", "frozen_h1_instFE", "frozen_h2", "frozen_h2_instFE"]
    rows = []
    for fy in w.index:
        rows.append([str(fy)] + ["" if pd.isna(w.loc[fy, c]) else f"{w.loc[fy, c]:.3f} ({s.loc[fy, c]:.3f})".replace("-", "$-$")
                                 for c in cols])
    zz = z[z["term"] == "lstrong"]
    for _, r in zz.iterrows():
        pass
    table("S22_year_slopes", "s22", "Year-specific slopes of log strong-tie partners in models where the slopes of "
          "distinct partners, prior awards, the volume-expected probability and the tier, EPSCoR and MSI "
          "indicators are also year-specific. In every design the FY2026 slope exceeds the slope of every "
          "pre-contraction year (rolling: 0.042 against a maximum of 0.031; frozen, two years ahead: 0.056 against "
          "$-$0.005; with institution fixed effects 0.067 and 0.068 against 0.047 and 0.023).",
          "FY & Rolling & Rolling, FE & Frozen 1 yr & Frozen 1 yr, FE & Frozen 2 yr & Frozen 2 yr, FE", rows, "lcccccc")


def s23():
    sv = pd.read_csv(os.path.join(R3, "S_severity_within.csv"))
    lg = pd.read_csv(os.path.join(R3, "G_logit_frozen.csv"))
    pp = pd.read_csv(os.path.join(R2, "J_pred_contrast.csv"))
    SN = {"sev_strong": "Severity $\\times$ strong-tie partners (log)", "sev_dist": "Severity $\\times$ distinct partners (log)"}
    PN = {"pooled": "pooled", "year_slopes": "year-specific network slopes", "contraction_rows_only": "FY2025--26 rows only"}
    AN = {"all": "All", "nonR1": "Non-R1", "academic": "Academic"}
    rows = [[f"{AN[r['sample']]}, {PN[r['spec']]}", SN[r["term"]], f"{r['est']:.3f} ({r['se']:.3f})".replace("-", "$-$"),
             pval(r["p"]), f"{int(r['nobs']):,}"] for _, r in sv.iterrows()]
    for _, r in pp.iterrows():
        rows.append(["Predicted", f"3 vs 1 recurring partners, {r['period']}",
                     f"{r['diff_3_vs_1']:.3f} ({r['se']:.3f})".replace("-", "$-$"), "", ""])
    for _, r in lg[lg["sample"].isin(["all", "academic"])].iterrows():
        se = "" if pd.isna(r["se"]) else f" ({r['se']:.3f})"
        rows.append([f"Logit, {AN[r['sample']].lower()}" + (" (R1 uninformative)" if r["sample"] == "all" else ""), r["quantity"].replace("AME", "AME of strong ties,").replace("log-odds c25_lstrong", "Strong ties $\\times$ FY2025 (log odds)").replace("log-odds c26_lstrong", "Strong ties $\\times$ FY2026 (log odds)"),
                     (f"{r['est']:.3f}" + se).replace("-", "$-$"), "" if pd.isna(r.get("p")) else pval(r["p"]),
                     "" if pd.isna(r["n"]) else f"{int(r['n']):,}"])
    table("S23_severity", "s23", "Severity of the contraction, predicted probabilities and logit models (frozen design). "
          "Severity is one minus the institution's base-window directorate shares weighted by each directorate's "
          "volume factor (mean 0.19 in FY2025 and 0.42 in FY2026; within-year standard deviations 0.11 and 0.07; "
          "near zero in most earlier years). It is defined for the 60,620 of 68,596 institution-years with an award "
          "in the four base years that define the shares (3,416 rows in each contraction year). Pooled: severity "
          "and its interactions with horizon--year fixed effects; year-specific network slopes: adds interactions "
          "of both network terms with every horizon--year; FY2025--26 rows only: contraction rows with year-specific "
          "network slopes. Predicted: difference in the probability of a new award between three and one recurring "
          "partners (model with recurring and non-recurring partners). Logit: same controls, average marginal "
          "effects (AME) of log strong-tie partners by period, differences with delta-method standard errors; "
          "standard errors clustered by institution.", "Sample & Term & Estimate (s.e.) & $p$ & $N$", rows, "llrrr")


def s24():
    mc = pd.read_csv(os.path.join(R2, "M_ppml_contrasts.csv"))
    es = pd.read_csv(os.path.join(R2, "M_epscor_event.csv"))
    rows = []
    for _, r in mc.iterrows():
        lab = r["model"].replace("M3_state_", "State clusters, ").replace("M3_", "Inst.\\ clusters, ")
        lab = lab.replace("amt", "dollars").replace(", n", ", awards")
        rows.append([lab, TN[r["term"]], f"{r['b25']:.3f} ({r['se25']:.3f})".replace("-", "$-$"),
                     f"{r['b26']:.3f} ({r['se26']:.3f})".replace("-", "$-$"),
                     f"{r['diff']:.3f} ({r['se_diff']:.3f})".replace("-", "$-$"), pval(r["p_diff"])])
    table("S24_ppml_contrasts", "s24", "PPML model M3: FY2025 and FY2026 interactions and their difference, with "
          "standard errors clustered by institution or by state.",
          "Model & Term & $\\times$FY2025 & $\\times$FY2026 & Difference & $p$", rows, "llcccc")
    w = es.pivot(index="fy", columns="outcome", values="est")
    s = es.pivot(index="fy", columns="outcome", values="se")
    rows = [[str(fy), f"{w.loc[fy, 'n']:.3f} ({s.loc[fy, 'n']:.3f})".replace("-", "$-$"),
             f"{w.loc[fy, 'amt']:.3f} ({s.loc[fy, 'amt']:.3f})".replace("-", "$-$")] for fy in w.index]
    table("S25_epscor_event", "s25", "EPSCoR event study (PPML, institution--directorate and directorate--year fixed "
          "effects, tier--year terms included, reference FY2024, standard errors clustered by state).",
          "FY & Awards & Dollars", rows, "lcc")


def s26():
    ni = pd.read_csv(os.path.join(R2, "N_concentration_its.csv"))
    VN = {"all": "All awards", "no_coop": "Without cooperative agreements", "standard_grants": "Standard grants",
          "below_p99": "Awards up to the 99th percentile"}
    MN = {"top50_amt": "Top 50, intended dollars", "top50_obl": "Top 50, obligated dollars",
          "fixed_top50_amt_byd": "Fixed FY2021--24 top 50, intended dollars"}
    rows = []
    for v in VN:
        for m in MN:
            for yr in [2025, 2026]:
                r = ni[(ni["variant"] == v) & (ni["metric"] == m) & (ni["year"] == yr)]
                if r.empty:
                    continue
                r = r.iloc[0]
                rows.append([VN[v], MN[m], str(yr), pct(r["obs"]), pct(r["pred"]), num(r["t"], 2), pval(r["p"]),
                             num(r["p_placebo"], 2)])
    table("S26_concentration", "s26", "Concentration of award dollars among the 50 largest recipients of each year and "
          "among a fixed group (the 50 largest by dollars in FY2021--2024), for all awards, without cooperative "
          "agreements, standard grants only, and awards up to the FY2013--2024 99th percentile of size "
          "(\\$4.0 million), with intended and obligated amounts; trend FY2013--2024.",
          "Awards & Measure & FY & Observed & Predicted & $t$ & $p$ & Placebo $p$", rows, "lllrrrrr")


def s27():
    o = pd.read_csv(os.path.join(R3, "B_rhem_pooled_boot.csv"))
    fp = pd.read_csv(os.path.join(R3, "P_rhem_funded_pool.csv"))
    sim = pd.read_csv(os.path.join(R3, "O_offset_simulation.csv"))
    un = pd.read_csv(os.path.join(R3, "O_rhem_exact_summary.csv"))
    un = un[un["model"] == "uncorrected"]
    NN = {"subrep": "Share of pairs with prior joint project", "act": "Mean log activity", "same_tier": "Single tier",
          "has_R1": "Includes R1", "share_epscor": "EPSCoR share", "share_msi": "MSI share"}
    f = lambda x: f"{x:.3f}".replace("-", "$-$")
    rows = []
    for yr, lab in [("", ""), ("p25_", " $\\times$ FY2025"), ("p26_", " $\\times$ FY2026")]:
        for t in NN:
            term = yr + t
            r = o[o["term"] == term].iloc[0]
            q = fp[fp["term"] == term]
            u = un[un["term"] == term]
            rows.append([NN[t] + lab, f"{f(r['coef'])} ({r['se_total']:.3f}) [{pval(r['p'])}]",
                         f"{f(r['coef_min'])} to {f(r['coef_max'])}", f"{r['se_boot']:.3f} [{pval(r['p_boot'])}]",
                         "" if q.empty else f"{f(q['coef'].iloc[0])} ({q['se'].iloc[0]:.3f}) [{pval(q['p'].iloc[0])}]",
                         "" if u.empty else f"{f(u['coef'].iloc[0])} ({u['se'].iloc[0]:.3f})"])
    d = o[o["term"] == "diff_p26_p25_subrep"].iloc[0]
    rows.append(["Prior-pair share, FY2026 $-$ FY2025", "", "", f"{f(d['coef_draw0'])}: {d['se_boot']:.3f} [{pval(d['p_boot'])}]", "", ""])
    g = sim.groupby("model")[["b_act", "b_z"]].agg(["mean", "std"])
    rows.append(["Simulation, activity (true 0.5)", f"{f(g.loc['corrected', ('b_act', 'mean')])} (sd {g.loc['corrected', ('b_act', 'std')]:.3f})",
                 "", "", "", f"{f(g.loc['uncorrected', ('b_act', 'mean')])} (sd {g.loc['uncorrected', ('b_act', 'std')]:.3f})"])
    rows.append(["Simulation, attribute (true 1.0)", f"{f(g.loc['corrected', ('b_z', 'mean')])} (sd {g.loc['corrected', ('b_z', 'std')]:.3f})",
                 "", "", "", f"{f(g.loc['uncorrected', ('b_z', 'mean')])} (sd {g.loc['uncorrected', ('b_z', 'std')]:.3f})"])
    table("S27_rhem_corrected", "s27", "Relational hyperevent model for the 9,747 of 10,577 funded multi-institution "
          "projects whose members were all active in the project's directorate in the five preceding years. Each "
          "control set is drawn by independent draws in which an institution is chosen with probability $p_m$ "
          "proportional to its recent awards in the directorate, redrawn if an institution repeats, so that the "
          "probability of a set is proportional to $\\prod_m p_m$ within a stratum; every candidate set enters with "
          "offset $-\\sum_m\\log p_m$. Pooled: mean over three control draws, standard error from Rubin's rules "
          "(within- plus between-draw variance) [$p$]; range over the draws. Bootstrap: 200 resamples of projects "
          "for one draw. Funded pool: controls drawn only from institutions funded in the event year (three draws). "
          "Uncorrected: no offset (mean over draws). Simulation: 20 replications of 1,500 events drawn from a "
          "full-risk-set model over 400 institutions with lognormal activity (sets of 2--4 members), estimated with "
          "ten sampled controls per event; mean and standard deviation of the estimates.",
          "Term & Pooled & Range & Bootstrap s.e.\\ [$p$] & Funded pool & Uncorrected", rows, "lccccc")


def s31():
    r = pd.read_csv(os.path.join(R3, "N_raw_gradient.csv"))
    TN2 = {"R2": "R2", "other academic": "Other academic", "non-academic": "Non-academic", "R1": "R1"}
    rows = [[TN2[x["tier"]], x["strong_grp"], f"{x['hist_mean']:.3f}", f"{int(x['hist_size']):,}",
             f"{x['fy26_mean']:.3f}", f"{int(x['fy26_size']):,}"] for _, x in r.iterrows() if x["tier"] != "R1"]
    table("S31_raw_gradient", "s31", "Share of institutions receiving a new award two years after the end of their "
          "five-year base window, by tier and number of strong-tie partners in the window: historical rows (outcomes "
          "FY2017--2024) and FY2026 (base window FY2020--2024). R1 universities, funded in every row, are omitted.",
          "Tier & Strong-tie partners & Historical share & $N$ & FY2026 share & $N$", rows, "llrrrr")


def s30():
    F = pd.read_csv(os.path.join(R3, "F_frozen_sensitivity.csv"))
    SN = {"transfer_prefix": "Transfers: abstract prefix", "transfer_none": "No transfer removal",
          "strict_map": "Unambiguous matches only", "no_epscor_prog": "EPSCoR programmes removed"}
    rows = []
    for _, r in F.iterrows():
        base, mdl = r["model"].rsplit("_J", 1)
        rows.append([SN[base], "Flexible" if mdl == "1" else "Inst.\\ FE", TN[r["term"]],
                     f"{r['b25']:.3f} ({r['se25']:.3f})".replace("-", "$-$"), f"{r['b26']:.3f} ({r['se26']:.3f})".replace("-", "$-$"),
                     f"{r['diff']:.3f} ({r['se_diff']:.3f})".replace("-", "$-$"), pval(r["p_diff"]),
                     "" if pd.isna(r["net26"]) else f"{r['net26']:.3f} ({r['se_net26']:.3f})".replace("-", "$-$"),
                     f"{int(r['nobs']):,}"])
    table("S30_frozen_sensitivity", "s30", "Frozen-network models of receiving a new award under alternative data "
          "construction: transfers identified by a repeated abstract prefix or not removed, organizations with "
          "ambiguous or unresolved IPEDS matches excluded, and awards from programmes that name EPSCoR removed. "
          "Columns as in Supplementary Table~\\ref{tab:s21}.",
          "Construction & Model & Term & $\\times$FY2025 & $\\times$FY2026 & Difference & $p$ & Net FY2026 & $N$", rows, "lllcccccr")


def s28():
    p = pd.read_csv(os.path.join(R2, "P_collab_participation.csv"))
    rows = [[str(r["fy"]), str(r["projects"]), str(r["cross_tier_projects"]), str(r["inst_R1"]), str(r["inst_R2"]),
             str(r["inst_other academic"]), str(r["inst_non-academic"]), str(r["projects_with_other_academic"]),
             str(r["projects_R1_other_academic"])] for _, r in p.iterrows()]
    table("S28_collab_participation", "s28", "Funded multi-institution projects by fiscal year: projects spanning more "
          "than one tier, institutions of each tier taking part in at least one collaborative project, projects "
          "with an other academic member, and projects joining an R1 university and an other academic institution.",
          "FY & Projects & Cross-tier & R1 & R2 & Other acad. & Non-acad. & With other acad. & R1 + other acad.",
          rows, "lrrrrrrrr")


def s29():
    q = pd.read_csv(os.path.join(R2, "Q_msi.csv"))
    QN = {"msi": "Any minority-serving", "hbcu": "Historically Black", "tribal": "Tribal", "hsi": "Hispanic-serving",
          "pbi": "Predominantly Black"}
    rows = []
    for g in QN:
        for m in ["unadjusted", "adjusted"]:
            d = q[(q["group"] == g) & (q["model"] == m)].set_index("term")
            rows.append([QN[g] if m == "unadjusted" else "", m, str(int(d["n_group"].iloc[0])),
                         f"{d.loc['g25', 'est']:.3f} ({d.loc['g25', 'se']:.3f})".replace("-", "$-$"), pval(d.loc["g25", "p"]),
                         f"{d.loc['g26', 'est']:.3f} ({d.loc['g26', 'se']:.3f})".replace("-", "$-$"), pval(d.loc["g26", "p"])])
    table("S29_msi", "s29", "Minority-serving institutions among R2 and other academic institutions in the rolling "
          "risk set: change in the probability of a new award in FY2025 and FY2026 relative to FY2016--2024, "
          "compared with other institutions of the same tiers, without controls (unadjusted) and with controls for "
          "prior awards, the volume-expected probability, tier, EPSCoR and strong-tie partners (adjusted). Hispanic-, "
          "predominantly Black- and Native American-serving status approximated from enrolment shares.",
          "Group & Model & $N$ & $\\times$FY2025 & $p$ & $\\times$FY2026 & $p$", rows, "llrcrcr")


def s0():
    rows = [["Awards harvested, FY2011--2026 (extracted 20 December 2026)", "187,533"],
            ["US organizations, three award types, research directorates", "181,278"],
            ["Transfers removed", "4,731"], ["Analysis sample", "176,547"],
            ["Projects (hyperedges)", "155,496"], ["Multi-institution projects, FY2011--2026 (campus level)", "14,235"],
            ["Multi-institution projects, FY2013--2026 (tier mixing)", "12,831"],
            ["Multi-institution projects, FY2016--2026 (hyperevent model)", "10,577"],
            ["  of which all members eligible as controls", "9,747"],
            ["Institution-years, rolling persistence models, FY2016--2026", "39,965"],
            ["  with institution fixed effects (singletons dropped)", "39,363"],
            ["Institution-years, frozen design (historical + contraction rows)", "68,596"],
            ["  contraction rows FY2025 / FY2026 (FY2020--2024 window)", "3,883 / 3,883"],
            ["Institution--directorate--year panel (PPML), academic, FY2013--2026", "79,184"]]
    table("S0_sample", "s0", "Sample construction.", "Step & Count", rows, "lr")


def main():
    p = pd.read_csv(os.path.join(R2, "P_collab_participation.csv"))
    print("check FY2013-2026 projects:", p["projects"].sum())
    s0()
    s18()
    s19()
    s20()
    s21()
    s22()
    s23()
    s24()
    s26()
    s27()
    s30()
    s31()
    s28()
    s29()


if __name__ == "__main__":
    main()
