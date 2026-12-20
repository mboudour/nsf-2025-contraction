#!/usr/bin/env python3
"""Step 8b. Figures for the manuscript (PDF + PNG in figures/) and their captions.

  fig1_funded_institutions   academic institutions funded per FY, 2013-2024
                             trend extended to 2025 with 95% prediction interval
  fig2_event_study           PPML event study of award counts, R2 and other
                             academic vs R1 (reference FY2024), 95% CI
  fig3_embeddedness          2025 interactions of the institution LPM across
                             history windows 3/5/7: strong-tie partners (a) and
                             tiers (b), 95% CI
  fig4a_quotient_2021_2024   tier quotient of the collaboration hypergraph,
  fig4b_quotient_2025        pooled FY2021-2024 and FY2025 (networkx +
                             pygraphviz; node area proportional to the number of
                             institutions; labels below every node; within-tier
                             weight as self-loop; caption reports the weighted
                             tier assortativity)
  figS1_assortativity        weighted tier assortativity by FY with the
                             curveball-null mean

Uses step7_rq3_rq4.py (same folder) and data/results from Steps 6-8a.
Output: figures/*.pdf, figures/*.png, figures/figure_captions.txt
"""
import os
import shutil
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import networkx as nx  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import step7_rq3_rq4 as s7  # noqa: E402

RES = os.path.join("data", "results")
FIG = "figures"
TIERS = s7.TIERS
COL = {"R1": "#257de0", "R2": "#f47230", "other academic": "#00b894", "non-academic": "#f2a600"}
LAB = {"R1": "R1", "R2": "R2", "other academic": "Other academic", "non-academic": "Non-academic"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
WCOL = "#c62828"   # edge-weight labels (red, distinct from the grey edges)
LABEL_AT = 0.30   # position of between-tier weight labels along each edge

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "legend.frameon": False, "savefig.dpi": 300, "savefig.bbox": "tight",
})


def save(fig, name):
    fig.savefig(os.path.join(FIG, name + ".pdf"))
    fig.savefig(os.path.join(FIG, name + ".png"))
    plt.close(fig)


def fig1(cap):
    d = pd.read_csv(os.path.join(RES, "rq1b_fixed_pop.csv"))
    d = d[d["pop"] == "academic"].sort_values("fy")
    pre = d[d["fy"] < 2025]
    x, y = pre["fy"].values.astype(float), pre["funded"].values.astype(float)
    r = stats.linregress(x, y)
    n = len(x)
    s = np.sqrt(((y - r.intercept - r.slope * x) ** 2).sum() / (n - 2))
    se = s * np.sqrt(1 + 1 / n + (2025 - x.mean()) ** 2 / ((x - x.mean()) ** 2).sum())
    yhat = r.intercept + r.slope * 2025
    q = stats.t.ppf(0.975, n - 2)
    obs = float(d.loc[d["fy"] == 2025, "funded"].iloc[0])
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    xx = np.arange(2013, 2026)
    ax.plot(xx, r.intercept + r.slope * xx, color=INK2, lw=1.2, ls="--", label="Trend 2013–2024")
    ax.errorbar([2025], [yhat], yerr=[[q * se], [q * se]], color=INK2, capsize=4, lw=1.2)
    ax.plot(d["fy"], d["funded"], color=COL["R1"], lw=2, marker="o", ms=5,
            markeredgecolor="white", markeredgewidth=1, label="Funded academic institutions")
    ax.annotate(f"{int(obs)} observed\n{yhat:.0f} predicted", xy=(2025, obs), xytext=(-100, 4),
                textcoords="offset points", color=INK, fontsize=8,
                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    ax.set_xlabel("Fiscal year")
    ax.set_ylabel("Institutions with ≥1 award")
    ax.set_xticks(xx[::2])
    ax.legend(loc="lower left", fontsize=8)
    save(fig, "fig1_funded_institutions")
    tval = (obs - yhat) / se
    cap.append(f"Figure 1. Academic institutions receiving at least one NSF award per fiscal year, among the "
               f"{int(d['size'].iloc[0])} academic institutions funded at least once in FY2013–2024. The dashed "
               f"line is the linear trend fitted on FY2013–2024; the bar marks its 95% prediction interval for "
               f"FY2025. Observed {int(obs)}, predicted {yhat:.0f} (t = {tval:.2f}).")


def fig2(cap):
    es = pd.read_csv(os.path.join(RES, "rq2_eventstudy.csv"))
    es = es[es["outcome"] == "n"].copy()
    es["fy"] = es["term"].str.extract(r"y(\d{4})_").astype(int)
    es["grp"] = es["term"].str.extract(r"_(R2|OTH)$")
    fig, ax = plt.subplots(figsize=(5.6, 3.2))
    ax.axhline(0, color=INK2, lw=0.8)
    ax.axvline(2024.5, color=INK2, lw=0.8, ls=":")
    for g, off, key in [("R2", -0.12, "R2"), ("OTH", 0.12, "other academic")]:
        e = es[es["grp"] == g].sort_values("fy")
        fy = np.append(e["fy"].values, 2024)
        est = np.append(e["Estimate"].values, 0.0)
        sd = np.append(e["Std. Error"].values, 0.0)
        o = np.argsort(fy)
        ax.errorbar(fy[o] + off, est[o], yerr=1.96 * sd[o], fmt="o", ms=5, color=COL[key],
                    markeredgecolor="white", markeredgewidth=1, capsize=0, lw=1.4, label=LAB[key])
    ax.set_xlabel("Fiscal year")
    ax.set_ylabel("Log award count relative to R1\n(reference FY2024)")
    ax.set_xticks(range(2013, 2026, 2))
    ax.legend(loc="lower right", fontsize=8)
    save(fig, "fig2_event_study")
    o25 = es[(es["fy"] == 2025) & (es["grp"] == "OTH")].iloc[0]
    cap.append("Figure 2. Event study of award counts in an institution × directorate × fiscal-year panel "
               "(Poisson pseudo-maximum likelihood with institution×directorate and directorate×year fixed "
               "effects, standard errors clustered by institution). Points are FY coefficients for R2 and other "
               "academic institutions relative to R1, with FY2024 as reference; bars are 95% confidence "
               f"intervals. Other academic institutions, FY2025: {o25['Estimate']:.3f} (SE {o25['Std. Error']:.3f}).")


def fig3(cap):
    w5 = pd.read_csv(os.path.join(RES, "rq3_inst_logit.csv")).assign(window=5)
    wo = pd.read_csv(os.path.join(RES, "si_r2_windows.csv"))
    wo = wo[wo["model"] == "RQ3b LPM"][["window", "term", "coef", "se", "p"]]
    d = pd.concat([w5[["window", "term", "coef", "se", "p"]], wo], ignore_index=True)
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0), gridspec_kw={"width_ratios": [1, 1.6]})
    ax = axes[0]
    e = d[d["term"] == "post_lstrong"].sort_values("window")
    ax.axhline(0, color=INK2, lw=0.8)
    ax.errorbar(e["window"], e["coef"], yerr=1.96 * e["se"], fmt="o", ms=6, color=COL["R1"],
                markeredgecolor="white", markeredgewidth=1, lw=1.4)
    ax.set_xticks([3, 5, 7])
    ax.set_xlim(2, 8)
    ax.set_xlabel("History window (years)")
    ax.set_ylabel("Change in 2025 funding probability")
    ax.set_title("a  Strong-tie partners (log)", loc="left", fontsize=9, color=INK)
    ax = axes[1]
    ax.axhline(0, color=INK2, lw=0.8)
    for term, key, off in [("post_R2", "R2", -0.25), ("post_OTH", "other academic", 0.0),
                           ("post_NONAC", "non-academic", 0.25)]:
        e = d[d["term"] == term].sort_values("window")
        ax.errorbar(e["window"] + off, e["coef"], yerr=1.96 * e["se"], fmt="o", ms=6, color=COL[key],
                    markeredgecolor="white", markeredgewidth=1, lw=1.4, label=LAB[key])
    ax.set_xticks([3, 5, 7])
    ax.set_xlim(2, 8)
    ax.set_xlabel("History window (years)")
    ax.set_title("b  Tier, relative to R1", loc="left", fontsize=9, color=INK)
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    save(fig, "fig3_embeddedness")
    e5 = d[(d["term"] == "post_lstrong") & (d["window"] == 5)].iloc[0]
    cap.append("Figure 3. FY2025 interactions in a linear probability model of being funded among institutions "
               "active in the preceding history window (FY2017–2025, fiscal-year fixed effects, standard errors "
               "clustered by institution), for windows of 3, 5 and 7 years. (a) Log number of strong-tie "
               "partners (at least two joint projects in the window); (b) tier indicators relative to R1. Bars "
               f"are 95% confidence intervals. Five-year window, strong ties: {e5['coef']:.3f} (p = {e5['p']:.3f}).")


def quotient(proj, attr, years):
    E = list(proj.loc[(proj["k"] >= 2) & proj["fy"].isin(years), "members"])
    tier = lambda i: attr["tier"].get(i, "non-academic")
    e = s7.mixing(E, tier, TIERS)
    r = s7.assort(e)
    card = {t: 0 for t in TIERS}
    for i in set().union(*E):
        card[tier(i)] += 1
    return e, r, card, len(E)


def draw_quotient(e, r, card, nmax, n_edges, title, name):
    tot = e.sum()
    G = nx.Graph()
    xy, wlab, radius_in = {}, [], {}
    pos = {"R1": (110, 440), "R2": (480, 440), "other academic": (480, 110), "non-academic": (110, 110)}  # points
    for t in TIERS:
        width = 1.5 * np.sqrt(card[t] / nmax)          # inches; area proportional to cardinality
        radius_in[t] = width
        G.add_node(t, label="", shape="circle", fixedsize="true", width=f"{width:.3f}",
                   style="filled", fillcolor=COL[t], color="white", penwidth="2")
        G.add_node("lbl_" + t, shape="plaintext", style="filled", fillcolor="white", fontname="Helvetica", fontsize="13", fontcolor=INK,
                   label=f"{LAB[t]}\nn = {card[t]}")
        xy[t] = (pos[t][0], pos[t][1])
        xy["lbl_" + t] = (pos[t][0], pos[t][1] - 36 * width - 24)
    for i, a in enumerate(TIERS):
        for j, b in enumerate(TIERS):
            if j < i:
                continue
            w = (e[i, i] if i == j else e[i, j] + e[j, i]) / tot
            if w < 0.005:
                continue
            G.add_edge(a, b, penwidth=f"{1 + 22 * w:.2f}", color="#9a9a9a")
            (xa, ya), (xb, yb) = pos[a], pos[b]
            if i == j:   # within-tier weight (loop): label just above the loop, right of the node
                wlab.append((f"w_{i}_{j}", w, (xa + 36 * radius_in[a] + 16, ya + 22)))
            else:        # between-tier weight: LABEL_AT of the way from the first tier to the second
                wlab.append((f"w_{i}_{j}", w, (xa + LABEL_AT * (xb - xa), ya + LABEL_AT * (yb - ya))))
    # weight labels are added last, after every node and edge, so they are drawn on top
    for k, w, (x, y) in wlab:
        G.add_node(k, shape="plaintext", style="filled", fillcolor="white", fontname="Helvetica",
                   fontsize="12", fontcolor=WCOL, label=f"{100 * w:.1f}%", margin="0.03,0.01",
                   width="0", height="0")
        xy[k] = (x, y)
    A = nx.nx_agraph.to_agraph(G)
    # positions are set on the AGraph directly: networkx's to_agraph rewrites a
    # "pos" node attribute differently across versions
    for n, (x, y) in xy.items():
        A.get_node(n).attr["pos"] = f"{x:.1f},{y:.1f}"
    A.graph_attr.update(splines="false", outputorder="edgesfirst", pad="0.3", fontname="Helvetica",
                        fontsize="13", labelloc="t", label=title)
    # node positions are fixed by us (points); `neato -n2` only routes the edges.
    # Called on the written DOT file so that every Graphviz version keeps the positions.
    dotfile = os.path.join(FIG, name + ".dot")
    A.write(dotfile)
    neato = shutil.which("neato")
    subprocess.run([neato, "-n2", "-Tpdf", dotfile, "-o", os.path.join(FIG, name + ".pdf")], check=True)
    subprocess.run([neato, "-n2", "-Gdpi=300", "-Tpng", dotfile, "-o", os.path.join(FIG, name + ".png")],
                   check=True)


def fig4(cap):
    inst, attr, proj, a = s7.load()
    pre = quotient(proj, attr, range(2021, 2025))
    post = quotient(proj, attr, [2025])
    nmax = max(max(pre[2].values()), max(post[2].values()))
    draw_quotient(pre[0], pre[1], pre[2], nmax, pre[3], "FY2021–2024", "fig4a_quotient_2021_2024")
    draw_quotient(post[0], post[1], post[2], nmax, post[3], "FY2025", "fig4b_quotient_2025")
    cap.append("Figure 4. Tier quotient of the multi-institution collaboration hypergraph, (a) pooled "
               f"FY2021–2024 ({pre[3]} hyperedges) and (b) FY2025 ({post[3]} hyperedges). Nodes are tiers, with "
               "area proportional to the number of institutions of the tier that took part in at least one "
               "collaborative project; edge widths and labels give the share of collaboration weight between "
               "(or, as loops, within) tiers, each hyperedge of size k contributing 1/(k−1) per member pair. "
               f"Weighted tier assortativity: r = {pre[1]:.3f} in FY2021–2024 and r = {post[1]:.3f} in FY2025.")
    return pre, post


def figS1(cap):
    d = pd.read_csv(os.path.join(RES, "rq4_by_fy.csv"))
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    ax.plot(d["fy"], d["null_mean_tier"], color=INK2, lw=1.2, ls="--", label="Curveball null mean")
    ax.plot(d["fy"], d["r_tier"], color=COL["R1"], lw=2, marker="o", ms=5, markeredgecolor="white",
            markeredgewidth=1, label="Observed")
    ax.set_xlabel("Fiscal year")
    ax.set_ylabel("Weighted tier assortativity r")
    ax.set_xticks(range(2013, 2026, 2))
    ax.legend(loc="upper right", fontsize=8)
    save(fig, "figS1_assortativity")
    cap.append("Figure S1. Weighted tier assortativity of the collaboration hypergraph by fiscal year "
               "(four tiers: R1, R2, other academic, non-academic) and the mean of 100 curveball "
               "randomizations that keep institution degrees and hyperedge sizes fixed.")


def main():
    os.makedirs(FIG, exist_ok=True)
    cap = []
    fig1(cap)
    fig2(cap)
    fig3(cap)
    fig4(cap)
    figS1(cap)
    with open(os.path.join(FIG, "figure_captions.txt"), "w") as f:
        f.write("\n\n".join(cap) + "\n")
    print("\n\n".join(cap))


if __name__ == "__main__":
    main()
