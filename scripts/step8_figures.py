#!/usr/bin/env python3
"""Step 8 (revised). Figures from data/results (Step 6) and the sensitivity runs.

  fig1_participation   a: academic institutions with >= 1 new award, FY2013-2026,
                       trend 2013-2024 with 95% prediction intervals for 2025-26;
                       b: observed / volume-expected number of funded institutions
                       by tier, FY2015-2026, with the 2015-2024 mean
  fig2_event_study     PPML event study of award counts, R2 and other academic vs
                       R1 (reference FY2024), FY2013-2026
  fig3_embeddedness    FY2025 and FY2026 changes in the association of strong-tie
                       and distinct partners with receiving a new award (models
                       C2 flexible, C3 institution FE, C4 non-R1; 3/5/7-year windows)
  fig4a/b/c_quotient   tier quotient of the collaboration hypergraph, FY2024,
                       FY2025, FY2026 (networkx + pygraphviz, positions fixed,
                       node area proportional to the number of institutions)
  figS1_assortativity  tier assortativity by FY, both weightings, curveball null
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
from nsf_core import TIERS, load  # noqa: E402
from step6_analysis import assort, mixing  # noqa: E402

RES = os.path.join("data", "results")
SENS = os.path.join("data", "sens")
FIG = "figures"
COL = {"R1": "#257de0", "R2": "#f47230", "other academic": "#00b894", "non-academic": "#f2a600",
       "academic": "#6c5ce7"}
LAB = {"R1": "R1", "R2": "R2", "other academic": "Other academic", "non-academic": "Non-academic",
       "academic": "All academic"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
WCOL = "#c62828"
LABEL_AT = 0.45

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


def fig1():
    m = pd.read_csv(os.path.join(RES, "A_by_fy.csv")).sort_values("fy")
    b = pd.read_csv(os.path.join(RES, "B_benchmark_by_fy.csv"))
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.0))
    ax = axes[0]
    pre = m[m["fy"] < 2025]
    x, y = pre["fy"].values.astype(float), pre["active_acad"].values.astype(float)
    r = stats.linregress(x, y)
    n = len(x)
    s = np.sqrt(((y - r.intercept - r.slope * x) ** 2).sum() / (n - 2))
    q = stats.t.ppf(0.975, n - 2)
    xx = np.arange(2013, 2027)
    ax.plot(xx, r.intercept + r.slope * xx, color=INK2, lw=1.1, ls="--", label="Trend 2013–2024")
    for t in [2025, 2026]:
        se = s * np.sqrt(1 + 1 / n + (t - x.mean()) ** 2 / ((x - x.mean()) ** 2).sum())
        ax.errorbar([t], [r.intercept + r.slope * t], yerr=q * se, color=INK2, capsize=3, lw=1.1)
    ax.plot(m["fy"], m["active_acad"], color=COL["academic"], lw=2, marker="o", ms=4.5,
            markeredgecolor="white", markeredgewidth=0.8, label="Observed")
    ax.set_xticks(range(2013, 2027, 2))
    ax.set_xlabel("Fiscal year")
    ax.set_ylabel("Academic institutions with ≥1 new award")
    ax.set_title("a", loc="left", fontsize=10, fontweight="bold", color=INK)
    ax.legend(loc="lower left", fontsize=8)
    ax = axes[1]
    d = b[b["bench"] == "p_dir"]
    for g in ["R2", "other academic"]:
        e = d[d["group"] == g].sort_values("fy")
        base = e.loc[e["fy"] <= 2024, "ratio"]
        ax.axhline(base.mean(), color=COL[g], lw=0.8, ls=":")
        ax.plot(e["fy"], e["ratio"], color=COL[g], lw=2, marker="o", ms=4.5, markeredgecolor="white",
                markeredgewidth=0.8, label=LAB[g])
    ax.axvline(2024.5, color=INK2, lw=0.8, ls=":")
    ax.set_xticks(range(2015, 2027, 2))
    ax.set_xlabel("Fiscal year")
    ax.set_ylabel("Observed / volume-expected\nfunded institutions")
    ax.set_title("b", loc="left", fontsize=10, fontweight="bold", color=INK)
    ax.legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    save(fig, "fig1_participation")


def fig2():
    es = pd.read_csv(os.path.join(RES, "D_eventstudy.csv"))
    es = es[es["outcome"] == "n"].copy()
    es["fy"] = es["term"].str.extract(r"y(\d{4})_").astype(int)
    es["grp"] = es["term"].str.extract(r"_(R2|OTH)$")
    fig, ax = plt.subplots(figsize=(5.8, 3.2))
    ax.axhline(0, color=INK2, lw=0.8)
    ax.axvline(2024.5, color=INK2, lw=0.8, ls=":")
    for g, off, key in [("R2", -0.12, "R2"), ("OTH", 0.12, "other academic")]:
        e = es[es["grp"] == g]
        fy = np.append(e["fy"].values, 2024)
        est = np.append(e["Estimate"].values, 0.0)
        sd = np.append(e["Std. Error"].values, 0.0)
        o = np.argsort(fy)
        ax.errorbar(fy[o] + off, est[o], yerr=1.96 * sd[o], fmt="o", ms=4.5, color=COL[key],
                    markeredgecolor="white", markeredgewidth=0.8, lw=1.3, label=LAB[key])
    ax.set_xlabel("Fiscal year")
    ax.set_ylabel("Log award count relative to R1\n(reference FY2024)")
    ax.set_xticks(range(2013, 2027, 2))
    ax.legend(loc="lower left", fontsize=8)
    save(fig, "fig2_event_study")


def fig3():
    """a: year-specific strong-tie slopes, frozen five-year networks (horizon 1
    and 2) and the rolling design; b: FY2025/FY2026 excess for other academic
    institutions under alternative volume benchmarks."""
    R2 = os.path.join("data", "results2")
    y = pd.read_csv(os.path.join(R2, "L_year_slopes_full.csv"))
    y = y[y["term"] == "lstrong"]
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.3), gridspec_kw={"width_ratios": [1.15, 1]})
    ax = axes[0]
    ax.axhline(0, color=INK2, lw=0.8)
    ax.axvline(2024.5, color=INK2, lw=0.8, ls=":")
    for dsg, off, colr, lab in [("frozen_h1", -0.15, COL["R2"], "Frozen network, 1 year ahead"),
                                ("frozen_h2", 0.0, COL["R1"], "Frozen network, 2 years ahead"),
                                ("rolling", 0.15, COL["other academic"], "Rolling network")]:
        e = y[y["design"] == dsg].sort_values("fy")
        ax.errorbar(e["fy"] + off, e["est"], yerr=1.96 * e["se"], fmt="o", ms=4, color=colr,
                    markeredgecolor="white", markeredgewidth=0.8, lw=1.1, label=lab)
    ax.set_xticks(range(2016, 2027, 2))
    ax.set_xlabel("Fiscal year of outcome")
    ax.set_ylabel("Slope of log strong-tie partners\n(probability of a new award)")
    ax.set_title("a", loc="left", fontsize=10, fontweight="bold", color=INK)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), fontsize=7, ncol=1)
    ax = axes[1]
    c = pd.read_csv(os.path.join(R2, "H_benchmarks_compare.csv"))
    c = c[c["group"] == "other academic"]
    nc = pd.read_csv(os.path.join(R2, "H_noclosed_compare.csv"))
    nc = nc[nc["group"] == "other academic"].assign(design="rolling", bench="noclosed")
    c = pd.concat([c, nc], ignore_index=True)
    rows = [("rolling", "dir_poisson", "Directorate, Poisson"), ("rolling", "dir_multinomial", "Directorate, multinomial"),
            ("rolling", "div_poisson", "Division, Poisson"), ("rolling", "prog_poisson", "Programme, Poisson"),
            ("rolling", "project_mc", "Projects resampled"), ("rolling", "noclosed", "Closed programmes removed"),
            ("frozen_h1", "dir_poisson", "Frozen 2021–24 base, directorate"),
            ("frozen_h2", "dir_poisson", "Frozen 2021–24 base, directorate"),
            ("frozen_h1", "project_mc", "Frozen 2021–24 base, projects"),
            ("frozen_h2", "project_mc", "Frozen 2021–24 base, projects")]
    labels = list(dict.fromkeys(r[2] for r in rows))
    ax.axvline(0, color=INK2, lw=0.8)
    for yr, off, colr in [(2025, -0.15, COL["R2"]), (2026, 0.15, COL["R1"])]:
        for dsg, b, lab in rows:
            r = c[(c["design"] == dsg) & (c["bench"] == b) & (c["year"] == yr)]
            if r.empty:
                continue
            yy = labels.index(lab) + off
            ax.plot(100 * r["excess"].iloc[0], yy, "o", ms=5, color=colr, markeredgecolor="white",
                    markeredgewidth=0.8, label=f"FY{yr}" if lab == labels[0] else None)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=7.5)
    ax.invert_yaxis()
    ax.set_xlabel("Funded other academic institutions,\n% relative to calibrated expectation")
    ax.set_title("b", loc="left", fontsize=10, fontweight="bold", color=INK)
    ax.legend(loc="center", fontsize=8)
    fig.tight_layout()
    save(fig, "fig3_embeddedness")


def draw_quotient(e, r, card, nmax, title, name):
    tot = e.sum()
    G = nx.Graph()
    xy, wlab, rad = {}, [], {}
    pos = {"R1": (130, 620), "R2": (700, 620), "other academic": (700, 130), "non-academic": (130, 130)}
    for t in TIERS:
        width = 1.5 * np.sqrt(card[t] / nmax)
        rad[t] = width
        G.add_node(t, label="", shape="circle", fixedsize="true", width=f"{width:.3f}",
                   style="filled", fillcolor=COL[t], color="white", penwidth="2")
        G.add_node("lbl_" + t, shape="plaintext", style="filled", fillcolor="white", fontname="Helvetica",
                   fontsize="30", fontcolor=INK, label=f"{LAB[t]}\nn = {card[t]}")
        xy[t] = pos[t]
        xy["lbl_" + t] = (pos[t][0], pos[t][1] - 36 * width - 52)
    for i, a in enumerate(TIERS):
        for j, b in enumerate(TIERS):
            if j < i:
                continue
            w = (e[i, i] if i == j else e[i, j] + e[j, i]) / tot
            if w < 0.005:
                continue
            G.add_edge(a, b, penwidth=f"{1 + 22 * w:.2f}", color="#9a9a9a")
            (xa, ya), (xb, yb) = pos[a], pos[b]
            if i == j:
                wlab.append((f"w_{i}_{j}", w, (xa + 36 * rad[a] + 70, ya + 40)))
            else:
                f = 0.28 if (xa != xb and ya != yb) else LABEL_AT
                wlab.append((f"w_{i}_{j}", w, (xa + f * (xb - xa), ya + f * (yb - ya))))
    for k, w, (x, y) in wlab:
        G.add_node(k, shape="plaintext", style="filled", fillcolor="white", fontname="Helvetica",
                   fontsize="30", fontcolor=WCOL, label=f"{100 * w:.1f}%", margin="0.03,0.01",
                   width="0", height="0")
        xy[k] = (x, y)
    A = nx.nx_agraph.to_agraph(G)
    for n, (x, y) in xy.items():
        A.get_node(n).attr["pos"] = f"{x:.1f},{y:.1f}"
    A.graph_attr.update(splines="false", outputorder="edgesfirst", pad="0.3", fontname="Helvetica",
                        fontsize="34", labelloc="t", label=f"{title}   (r = {r:.3f})")
    dotfile = os.path.join(FIG, name + ".dot")
    A.write(dotfile)
    neato = shutil.which("neato")
    subprocess.run([neato, "-n2", "-Tpdf", dotfile, "-o", os.path.join(FIG, name + ".pdf")], check=True)
    subprocess.run([neato, "-n2", "-Gdpi=300", "-Tpng", dotfile, "-o", os.path.join(FIG, name + ".png")],
                   check=True)


def fig4():
    a, attr, proj = load()
    tier = lambda i: attr["tier"].get(i, "non-academic")
    out = {}
    for fy in [2024, 2025, 2026]:
        E = list(proj.loc[(proj["k"] >= 2) & (proj["fy"] == fy), "members"])
        e = mixing(E, tier, TIERS, "participant")
        card = {t: 0 for t in TIERS}
        for i in set().union(*E):
            card[tier(i)] += 1
        out[fy] = (e, assort(e), card, len(E))
    nmax = max(max(v[2].values()) for v in out.values())
    for fy, tag in [(2024, "a"), (2025, "b"), (2026, "c")]:
        e, r, card, n = out[fy]
        draw_quotient(e, r, card, nmax, f"FY{fy}", f"fig4{tag}_quotient_{fy}")
    return {fy: (v[1], v[3], v[2]) for fy, v in out.items()}


def figS1():
    d = pd.read_csv(os.path.join(RES, "F_mixing.csv"))
    fig, ax = plt.subplots(figsize=(5.6, 3.0))
    ax.plot(d["fy"], d["null_mean_participant"], color=INK2, lw=1.1, ls="--", label="Curveball null mean")
    ax.plot(d["fy"], d["r_participant"], color=COL["R1"], lw=2, marker="o", ms=4.5, markeredgecolor="white",
            markeredgewidth=0.8, label="Participant-weighted")
    ax.plot(d["fy"], d["r_project"], color=COL["R2"], lw=2, marker="s", ms=4, markeredgecolor="white",
            markeredgewidth=0.8, label="Project-weighted")
    ax.set_xlabel("Fiscal year")
    ax.set_ylabel("Weighted tier assortativity r")
    ax.set_xticks(range(2013, 2027, 2))
    ax.legend(loc="upper left", fontsize=8)
    save(fig, "figS1_assortativity")


def main():
    os.makedirs(FIG, exist_ok=True)
    fig1()
    fig2()
    fig3()
    q = fig4()
    figS1()
    for fy, (r, n, card) in q.items():
        print(fy, f"r={r:.3f}", f"hyperedges={n}", card)


if __name__ == "__main__":
    main()
