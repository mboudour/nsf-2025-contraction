"""Third-round analyses (results in data/results3).

  S  severity interaction with year-specific network slopes (within-year gradient)
  G  logit with the frozen design: full sample, non-R1, academic; AMEs by period
     and FY2026-FY2025 contrast on the probability scale (delta method)
  R  route outcomes: counts and net slopes (disjoint by a priority rule)
  F  frozen model J1 under construction sensitivities (transfers, strict
     matching, EPSCoR programmes removed)
  O  hyperevent model with an exact sampled-alternatives correction:
     control sets drawn by independent PPS member draws with replacement,
     redrawn when a member repeats; P(S) is proportional to prod p_m within a
     stratum, so -sum log p_m is the exact log-probability offset up to a
     stratum constant, which cancels in the conditional likelihood.

Usage: python scripts/step6c_revision3.py [s,g,r,f,o]
"""
import os
import sys

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

sys.path.insert(0, os.path.dirname(__file__))
from nsf_core import ACAD, History, lincom, load  # noqa: E402
import step6b_revision as B  # noqa: E402
from step6_analysis import feats  # noqa: E402
import pyfixest as pf  # noqa: E402

RES = os.path.join("data", "results3")
SEED = 20261225
FLEX, TIERX = B.FLEX, B.TIERX


def W(n):
    return os.path.join(RES, n)


def log(L, *x):
    s = " ".join(str(v) for v in x)
    print(s, flush=True)
    L.append(s)


def frozen():
    return pd.read_parquet(os.path.join("data", "results2", "J_frozen_rows.parquet"))


# ------------------------------------------------------------------ S
def part_s(L):
    d = frozen()
    log(L, "S rows:", len(d), "with severity:", int(d["sev"].notna().sum()),
        "missing severity (no award in the four base years used for shares):", int(d["sev"].isna().sum()))
    log(L, "S rows by period with severity:",
        d.assign(per=np.where(d.c25 == 1, "c25", np.where(d.c26 == 1, "c26", "hist")))
        .dropna(subset=["sev"]).groupby("per").size().to_dict())
    out = []
    for lab, q0 in [("all", d), ("nonR1", d[d["tier"] != "R1"]), ("academic", d[d["tier"].isin(ACAD)])]:
        q = q0.dropna(subset=["sev"]).copy()
        q["sev_c"] = q["sev"]
        q["sev_strong"] = q["sev"] * q["lstrong"]
        q["sev_dist"] = q["sev"] * q["ldistinct"]
        yrs = []
        for g in sorted(q["fy_h"].unique())[1:]:
            for c in ["lstrong", "ldistinct"]:
                q[f"yh{g}_{c}"] = (q["fy_h"] == g) * q[c]
                yrs.append(f"yh{g}_{c}")
        for spec, extra in [("pooled", []), ("year_slopes", yrs)]:
            rhs = FLEX + ["lstrong", "ldistinct"] + TIERX + ["sev_c", "sev_strong", "sev_dist"] + extra
            fit = pf.feols(f"funded ~ {' + '.join(rhs)} | fy_h", data=q, vcov={"CRV1": "inst_id"})
            td = fit.tidy()
            for c in ["sev_strong", "sev_dist"]:
                out.append(dict(sample=lab, spec=spec, term=c, est=td.loc[c, "Estimate"], se=td.loc[c, "Std. Error"],
                                p=td.loc[c, "Pr(>|t|)"], nobs=fit._N))
        # within contraction years only (FY2025 and FY2026 rows, separate slopes by year)
        c = q[(q.c25 == 1) | (q.c26 == 1)].copy()
        c["c26_lstrong"] = c["c26"] * c["lstrong"]
        c["c26_ldistinct"] = c["c26"] * c["ldistinct"]
        rhs = FLEX + ["lstrong", "ldistinct", "c26_lstrong", "c26_ldistinct"] + TIERX + ["sev_c", "sev_strong", "sev_dist"]
        fit = pf.feols(f"funded ~ {' + '.join(rhs)} | fy", data=c, vcov={"CRV1": "inst_id"})
        td = fit.tidy()
        for cc in ["sev_strong", "sev_dist"]:
            out.append(dict(sample=lab, spec="contraction_rows_only", term=cc, est=td.loc[cc, "Estimate"],
                            se=td.loc[cc, "Std. Error"], p=td.loc[cc, "Pr(>|t|)"], nobs=fit._N))
        log(L, f"S severity SD within FY2025 / FY2026 rows ({lab}):",
            round(c.loc[c.c25 == 1, "sev"].std(), 3), round(c.loc[c.c26 == 1, "sev"].std(), 3))
    S = pd.DataFrame(out)
    S.to_csv(W("S_severity_within.csv"), index=False)
    log(L, S.round(4).to_string(index=False))


# ------------------------------------------------------------------ G
def logit_ame(d, label, L):
    nl = d.copy()
    for p in ["c25", "c26"]:
        for c in ["lstrong", "ldistinct"]:
            nl[f"{p}_{c}"] = nl[p] * nl[c]
    for c in ["lstrong", "ldistinct"]:
        nl[f"h2_{c}"] = nl["h2"] * nl[c]
    tiers = [x for x in TIERX if nl[x].std() > 0]
    Xl = FLEX + ["lstrong", "ldistinct", "h2_lstrong", "h2_ldistinct"] + tiers + \
        ["c25_lstrong", "c26_lstrong", "c25_ldistinct", "c26_ldistinct"]
    fyd = pd.get_dummies(nl["fy_h"], prefix="fh", drop_first=True, dtype=float)
    Xm = sm.add_constant(pd.concat([nl[Xl].astype(float), fyd], axis=1))
    lg = sm.Logit(nl["funded"].astype(float), Xm).fit(disp=0, maxiter=300, cov_type="cluster",
                                                       cov_kwds={"groups": pd.factorize(nl["inst_id"])[0]})
    beta, V = lg.params.values, lg.cov_params().values
    cols = list(Xm.columns)
    Xv = Xm.values
    masks = {"historical h=1": ((nl["h"] == 1) & (nl["fy"] <= 2024)).values,
             "historical h=2": ((nl["h"] == 2) & (nl["fy"] <= 2024)).values,
             "FY2025": (nl["c25"] == 1).values, "FY2026": (nl["c26"] == 1).values}
    names = {"historical h=1": ["lstrong"], "historical h=2": ["lstrong", "h2_lstrong"],
             "FY2025": ["lstrong", "c25_lstrong"], "FY2026": ["lstrong", "h2_lstrong", "c26_lstrong"]}

    def ame(b, per):
        m = masks[per]
        p = 1 / (1 + np.exp(-(Xv[m] @ b)))
        return float((p * (1 - p)).mean() * sum(b[cols.index(n)] for n in names[per]))

    def grad(f, b, eps=1e-6):
        g = np.zeros(len(b))
        for j in range(len(b)):
            e = np.zeros(len(b))
            e[j] = eps
            g[j] = (f(b + e) - f(b - e)) / (2 * eps)
        return g

    out = []
    for per in masks:
        f = lambda b, per=per: ame(b, per)
        g = grad(f, beta)
        out.append(dict(sample=label, quantity=f"AME {per}", est=f(beta), se=float(np.sqrt(g @ V @ g)), n=int(masks[per].sum())))
    for a1, a2, lab in [("FY2025", "historical h=1", "AME FY2025 - historical h=1"),
                        ("FY2026", "historical h=2", "AME FY2026 - historical h=2"),
                        ("FY2026", "FY2025", "AME FY2026 - FY2025")]:
        f = lambda b, a1=a1, a2=a2: ame(b, a1) - ame(b, a2)
        g = grad(f, beta)
        e, s = f(beta), float(np.sqrt(g @ V @ g))
        out.append(dict(sample=label, quantity=lab, est=e, se=s, p=2 * stats.norm.sf(abs(e / s)), n=np.nan))
    for c in ["c25_lstrong", "c26_lstrong"]:
        out.append(dict(sample=label, quantity=f"log-odds {c}", est=lg.params[c], se=lg.bse[c], p=lg.pvalues[c], n=len(nl)))
    return out


def part_g(L):
    d = frozen()
    out = []
    for lab, q in [("all", d), ("nonR1", d[d["tier"] != "R1"]), ("academic", d[d["tier"].isin(ACAD)]),
                   ("academic_nonR1", d[d["tier"].isin(["R2", "other academic"])])]:
        out += logit_ame(q, lab, L)
    G = pd.DataFrame(out)
    G.to_csv(W("G_logit_frozen.csv"), index=False)
    log(L, "\nG logit, frozen design, AMEs of log strong-tie partners:")
    log(L, G.round(4).to_string(index=False))


# ------------------------------------------------------------------ R
def part_r(L):
    d = frozen()
    c = d[(d.c25 == 1) | (d.c26 == 1)]
    tab = c.groupby("fy")[["funded", "funded_prior", "funded_other"]].sum()
    log(L, "\nR routes among contraction rows (disjoint: an institution with any award shared with a base-window "
        "partner is counted under 'prior'; the two indicators sum to 'funded'):")
    log(L, tab.to_string())
    log(L, "check prior+other==funded:", bool(((d.funded_prior + d.funded_other) == d.funded).all()))
    C = pd.read_csv(os.path.join("data", "results2", "J_frozen_contrasts.csv"))
    r = C[C["model"].isin(["J1_frozen", "J6_route_prior", "J7_route_other"]) & (C["term"] == "lstrong")]
    r.to_csv(W("R_route_slopes.csv"), index=False)
    log(L, r.round(4).to_string(index=False))
    # mean outcome and strong-tie gradient in raw terms, FY2026
    c26 = d[d.c26 == 1].copy()
    c26["strong_grp"] = pd.cut(c26["n_strong"], [-1, 0, 1, 3, 1e9], labels=["0", "1", "2-3", "4+"])
    log(L, c26.groupby("strong_grp", observed=True)[["funded", "funded_prior", "funded_other"]].mean().round(3).to_string())


# ------------------------------------------------------------------ F
def part_f(L):
    out = []
    net = ["lstrong", "ldistinct"]
    inter = net + ["pexp", "lprior"] + TIERX
    for lab, kw in [("transfer_prefix", dict(proc="data/proc_prefix")), ("transfer_none", dict(proc="data/proc_none")),
                    ("strict_map", dict(strict_map=True)), ("no_epscor_prog", dict(drop_epscor_prog=True))]:
        a, attr, proj = load(**kw)
        a = a[a["fy"].between(2011, 2026)].copy()
        hist = History(a, proj)
        d = B.design_frozen(a, attr, hist, proj)
        for flab, fe in [("J1", "fy_h"), ("J2_FE", "inst_id + fy_h")]:
            fit, coef, cov, td = B.fit_lpm(d, "funded", FLEX + net + TIERX, inter, ["c25", "c26"], fe, label=lab)
            for r in B.contrasts(coef, cov, f"{lab}_{flab}", ["lstrong", "ldistinct", "OTH", "epscor"]):
                r["nobs"] = fit._N
                out.append(r)
        log(L, f"F {lab}: done, rows {len(d)}")
    F = pd.DataFrame(out)
    F.to_csv(W("F_frozen_sensitivity.csv"), index=False)
    log(L, "\nF frozen design under construction sensitivities:")
    log(L, F.round(4).to_string(index=False))


# ------------------------------------------------------------------ O
def draw_set(ids, pw, k, rng, max_tries=2000):
    for _ in range(max_tries):
        s = rng.choice(len(ids), size=k, replace=True, p=pw)
        if len(set(s)) == k:
            return ids[s]
    return None


def part_o(L, w=5, k_ctrl=10, draws=3):
    a, attr, proj = load()
    a = a[a["fy"].between(2011, 2026)].copy()
    hist = History(a, proj)
    ev = proj[(proj["k"] >= 2) & proj["fy"].between(2011 + w, 2026)]
    dir_act = a.groupby(["fy", "dirAbbr", "inst_id"]).size()
    X = ["subrep", "act", "same_tier", "has_R1", "share_epscor", "share_msi"]
    allres, stats_rows = [], []
    for dr_i in range(draws):
        rng = np.random.default_rng(SEED + dr_i)
        rows = []
        n_ev = n_elig = n_fail = 0
        for fy, g in ev.groupby("fy"):
            H = hist.window(fy, w)
            dsub = dir_act.loc[fy - w:fy - 1].groupby(level=["dirAbbr", "inst_id"]).sum()
            pools = {}
            for sid, mem, dr in zip(g["project_id"], g["members"], g["dir"]):
                n_ev += 1
                if dr not in pools:
                    if dr in dsub.index.get_level_values(0):
                        pool = dsub.loc[dr]
                        pw = pool.values.astype(float) / pool.values.sum()
                        pools[dr] = (pool.index.values, pw, dict(zip(pool.index.values, np.log(pw))))
                    else:
                        pools[dr] = None
                P = pools[dr]
                k = len(mem)
                if P is None or len(P[0]) < k or any(m not in P[2] for m in mem):
                    continue
                ids, pw, lp = P
                ctrls = []
                for _ in range(k_ctrl):
                    s = draw_set(ids, pw, k, rng)
                    if s is None:
                        break
                    ctrls.append(s)
                if len(ctrls) < k_ctrl:
                    n_fail += 1
                    continue
                n_elig += 1
                rows.append(dict(stratum=sid, fy=fy, y=1, off=-sum(lp[m] for m in mem), **feats(list(mem), H, attr)))
                for s in ctrls:
                    rows.append(dict(stratum=sid, fy=fy, y=0, off=-sum(lp[m] for m in s), **feats(list(s), H, attr)))
        d = pd.DataFrame(rows)
        stats_rows.append(dict(draw=dr_i, events=n_ev, eligible=n_elig, failed_draws=n_fail))
        for yr in [25, 26]:
            for c in X:
                d[f"p{yr}_{c}"] = (d["fy"] == 2000 + yr) * d[c]
        cols = X + [f"p{yr}_{c}" for yr in [25, 26] for c in X]
        wv = d.groupby("stratum")[cols].transform(lambda v: v - v.mean()).abs().sum()
        cols = [c for c in cols if wv[c] > 1e-9]
        for corr in ["corrected", "uncorrected"]:
            off = d["off"].values if corr == "corrected" else np.zeros(len(d))
            b, V, ok = B.clogit(d["y"].values, d[cols].values, d["stratum"].values, off)
            se = np.sqrt(np.diag(V))
            i25, i26 = cols.index("p25_subrep"), cols.index("p26_subrep")
            dv = b[i26] - b[i25]
            dse = np.sqrt(V[i26, i26] + V[i25, i25] - 2 * V[i25, i26])
            for j, c in enumerate(cols):
                allres.append(dict(draw=dr_i, model=corr, term=c, coef=b[j], se=se[j], p=2 * stats.norm.sf(abs(b[j] / se[j]))))
            allres.append(dict(draw=dr_i, model=corr, term="diff_p26_p25_subrep", coef=dv, se=dse,
                               p=2 * stats.norm.sf(abs(dv / dse))))
        log(L, f"O draw {dr_i}:", stats_rows[-1])
    O = pd.DataFrame(allres)
    O.to_csv(W("O_rhem_exact.csv"), index=False)
    summ = O.groupby(["model", "term"]).agg(coef=("coef", "mean"), coef_min=("coef", "min"), coef_max=("coef", "max"),
                                            se=("se", "mean"), p_median=("p", "median")).reset_index()
    summ.to_csv(W("O_rhem_exact_summary.csv"), index=False)
    pd.DataFrame(stats_rows).to_csv(W("O_rhem_exact_eligibility.csv"), index=False)
    log(L, "\nO hyperevent model, exact correction:")
    log(L, summ.round(4).to_string(index=False))


def main():
    os.makedirs(RES, exist_ok=True)
    parts = sys.argv[1].split(",") if len(sys.argv) > 1 else ["s", "g", "r", "f", "o"]
    L = []
    for p, fn in [("s", part_s), ("g", part_g), ("r", part_r), ("f", part_f), ("o", part_o)]:
        if p in parts:
            fn(L)
            with open(W(f"summary_{p}.txt"), "w") as f:
                f.write("\n".join(L) + "\n")
            L = []


if __name__ == "__main__":
    main()
