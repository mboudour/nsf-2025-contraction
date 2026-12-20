#!/usr/bin/env python3
"""Step 7 of 8. RQ3 (protection by recurring collaboration), RQ4 (segregation
across tiers), and the fixed-population concentration check for RQ1.

Hyperedges: multi-institution projects (Step 3), members = inst_id (Step 4).
History window: the 5 fiscal years before the event year.

RQ1b  Gini of award dollars and counts over a FIXED population (every
      inst_id with an award in FY2013-2024, zeros included), all and
      academic only; interrupted time series as in Step 6.

RQ3a  Relational hyperevent model by case-control sampling: each observed
      hyperevent in FY2016-2025 is a stratum with K size-matched random
      non-events drawn from the risk set (institutions with a project in the
      window). Conditional logit on
        rep_exact  the same institution set had a joint project in the window
        subrep     share of member pairs with a joint project in the window
        pair_fam   mean log(1 + joint projects) over member pairs
        act        mean log(1 + projects) of members
        same_tier, has_R1, share_epscor, share_msi
      and their interactions with post (FY2025). Event-study variant:
      subrep x FY dummies (reference FY2024).
RQ3b  Institution level: P(funded in FY t | active in t-5..t-1), FY2017-2025,
      linear probability model with FY FE, SE clustered by institution, on
      log prior projects, strong-tie partners (>= 2 joint projects in the
      window, log1p), tier, EPSCoR, MSI, and interactions with post.

RQ4   Tier quotient of the collaboration hypergraph per FY: clique expansion
      with weight 1/(k-1) per pair so each hyperedge counts once; weighted
      categorical assortativity r over tiers (R1, R2, other academic,
      non-academic) and over R1 vs non-R1; share of cross-tier hyperedges.
      Null: curveball randomization of the institution x hyperedge incidence
      (degrees and hyperedge sizes fixed), N_NULL samples per FY -> z-scores.
      Interrupted time series for r and z.

Output: data/results/rq1b_fixed_pop.csv, rq3_rhem.csv, rq3_eventstudy.csv,
        rq3_inst_logit.csv, rq4_by_fy.csv, rq4_its.csv, rq4_quotient_weights.csv
        step7_summary.txt
"""
import itertools
import os
import random
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.discrete.conditional_models import ConditionalLogit

PROC = os.path.join("data", "processed")
RES = os.path.join("data", "results")
WIN = 5
K_CTRL = 10
N_NULL = 100
SEED = 20251
TIERS = ["R1", "R2", "other academic", "non-academic"]


def read(name, **kw):
    p = os.path.join(PROC, name + ".parquet")
    return pd.read_parquet(p) if os.path.exists(p) else pd.read_csv(os.path.join(PROC, name + ".csv.gz"), **kw)


def gini(x):
    x = np.sort(np.asarray(x, float))
    n = len(x)
    if n == 0 or x.sum() == 0:
        return np.nan
    return (2 * np.sum(np.arange(1, n + 1) * x) / (n * x.sum())) - (n + 1) / n


def its(df, col, y0=2013):
    d = df[df["fy"] >= y0]
    pre = d[d["fy"] < 2025]
    x, y = pre["fy"].values.astype(float), pre[col].values.astype(float)
    r = stats.linregress(x, y)
    n = len(x)
    s = np.sqrt(((y - r.intercept - r.slope * x) ** 2).sum() / (n - 2))
    se = s * np.sqrt(1 + 1 / n + (2025 - x.mean()) ** 2 / ((x - x.mean()) ** 2).sum())
    yobs = float(d.loc[d["fy"] == 2025, col].iloc[0])
    yhat = r.intercept + r.slope * 2025
    t = (yobs - yhat) / se
    plac = []
    for yr in range(y0 + 4, 2025):
        q = d[d["fy"] < yr]
        xq, yq = q["fy"].values.astype(float), q[col].values.astype(float)
        rq = stats.linregress(xq, yq)
        sq = np.sqrt(((yq - rq.intercept - rq.slope * xq) ** 2).sum() / (len(xq) - 2))
        sp = sq * np.sqrt(1 + 1 / len(xq) + (yr - xq.mean()) ** 2 / ((xq - xq.mean()) ** 2).sum())
        plac.append((float(d.loc[d["fy"] == yr, col].iloc[0]) - rq.intercept - rq.slope * yr) / sp)
    plac = np.abs(np.array(plac))
    return dict(metric=col, obs_2025=yobs, pred_2025=yhat, diff=yobs - yhat, t=t,
                p=2 * stats.t.sf(abs(t), n - 2), n_placebo=len(plac),
                p_placebo=(1 + (plac >= abs(t)).sum()) / (1 + len(plac)))


def load():
    inst = pd.read_csv(os.path.join(PROC, "institutions_class.csv"), dtype={"inst_key_c": str})
    k2i = dict(zip(inst["inst_key_c"], inst["inst_id"]))
    attr = inst.drop_duplicates("inst_id").set_index("inst_id")[["tier", "epscor", "msi_any"]]
    proj = read("projects")
    proj["members"] = proj["inst_keys"].map(lambda s: frozenset(k2i.get(k, k) for k in str(s).split("|")))
    proj["k"] = proj["members"].map(len)
    a = read("awards_analysis", dtype={"id": str})
    a["inst_id"] = a["inst_key_c"].map(k2i).fillna(a["inst_key_c"])
    return inst, attr, proj, a


# ---------------------------------------------------------------- RQ1b
def rq1b(a, attr):
    a = a[a["fy"].between(2013, 2025)].copy()
    a["amt"] = a["estimatedTotalAmt"].fillna(0)
    pop = a.loc[a["fy"] < 2025, "inst_id"].unique()
    acad = [i for i in pop if attr["tier"].get(i, "non-academic") != "non-academic"]
    tab = a.groupby(["inst_id", "fy"]).agg(n=("id", "size"), amt=("amt", "sum")).reset_index()
    rows = []
    for fy in range(2013, 2026):
        g = tab[tab["fy"] == fy].set_index("inst_id")
        for lab, P in [("all", pop), ("academic", acad)]:
            n = g["n"].reindex(P).fillna(0)
            m = g["amt"].reindex(P).fillna(0)
            rows.append(dict(fy=fy, pop=lab, size=len(P), funded=int((n > 0).sum()),
                             gini_n=gini(n), gini_amt=gini(m)))
    df = pd.DataFrame(rows)
    out = []
    for lab in ["all", "academic"]:
        d = df[df["pop"] == lab]
        for c in ["gini_n", "gini_amt", "funded"]:
            out.append(dict(pop=lab, **its(d, c)))
    return df, pd.DataFrame(out)


# ---------------------------------------------------------------- history
def build_history(proj):
    ev = proj[proj["k"] >= 2]
    node_y = defaultdict(Counter)   # fy -> Counter(inst)
    pair_y = defaultdict(Counter)   # fy -> Counter(pair)
    set_y = defaultdict(Counter)    # fy -> Counter(frozenset)
    for fy, mem in zip(proj["fy"], proj["members"]):
        node_y[fy].update(mem)
    for fy, mem in zip(ev["fy"], ev["members"]):
        set_y[fy][mem] += 1
        pair_y[fy].update(frozenset(p) for p in itertools.combinations(sorted(mem), 2))
    return node_y, pair_y, set_y


def window(cnt_y, fy):
    c = Counter()
    for y in range(fy - WIN, fy):
        c.update(cnt_y.get(y, {}))
    return c


def feats(mem, nodes, pairs, sets, attr):
    mem = sorted(mem)
    pp = [frozenset(p) for p in itertools.combinations(mem, 2)]
    pc = [pairs.get(p, 0) for p in pp]
    tiers = [attr["tier"].get(i, "non-academic") for i in mem]
    return dict(rep_exact=int(sets.get(frozenset(mem), 0) > 0),
                subrep=float(np.mean([c > 0 for c in pc])),
                pair_fam=float(np.mean(np.log1p(pc))),
                act=float(np.mean([np.log1p(nodes.get(i, 0)) for i in mem])),
                same_tier=int(len(set(tiers)) == 1),
                has_R1=int("R1" in tiers),
                share_epscor=float(np.mean([bool(attr["epscor"].get(i, False)) for i in mem])),
                share_msi=float(np.mean([bool(attr["msi_any"].get(i, False)) for i in mem])))


# ---------------------------------------------------------------- RQ3a
def rq3a(proj, attr, hist):
    rng = random.Random(SEED)
    node_y, pair_y, set_y = hist
    ev = proj[(proj["k"] >= 2) & proj["fy"].between(2016, 2025)]
    rows = []
    for fy, g in ev.groupby("fy"):
        nodes, pairs, sets = window(node_y, fy), window(pair_y, fy), window(set_y, fy)
        risk = sorted(nodes)
        for sid, mem in zip(g["project_id"], g["members"]):
            k = len(mem)
            rows.append(dict(stratum=sid, fy=fy, y=1, k=k, **feats(mem, nodes, pairs, sets, attr)))
            for _ in range(K_CTRL):
                rows.append(dict(stratum=sid, fy=fy, y=0, k=k,
                                 **feats(rng.sample(risk, k), nodes, pairs, sets, attr)))
    d = pd.DataFrame(rows)
    d["post"] = (d["fy"] == 2025).astype(int)
    # rep_exact equals subrep for two-member sets and pair_fam tracks subrep, so
    # only subrep enters (rep_exact is reported descriptively)
    X = ["subrep", "act", "same_tier", "has_R1", "share_epscor", "share_msi"]
    for c in X:
        d["post_" + c] = d["post"] * d[c]
    cols = X + ["post_" + c for c in X]
    res = ConditionalLogit(d["y"], d[cols], groups=d["stratum"]).fit(disp=0)
    out = pd.DataFrame({"term": cols, "coef": res.params.values, "se": res.bse.values,
                        "p": res.pvalues.values})
    # event study for subrep and same_tier
    es_cols = []
    for yr in range(2016, 2026):
        if yr == 2024:
            continue
        for v in ["subrep", "same_tier"]:
            c = f"{v}_y{yr}"
            d[c] = d[v] * (d["fy"] == yr)
            es_cols.append(c)
    base = ["subrep", "same_tier", "act", "has_R1", "share_epscor", "share_msi"]
    r2 = ConditionalLogit(d["y"], d[base + es_cols], groups=d["stratum"]).fit(disp=0)
    es = pd.DataFrame({"term": base + es_cols, "coef": r2.params.values, "se": r2.bse.values,
                       "p": r2.pvalues.values})
    desc = d[d["y"] == 1].groupby("fy")[["rep_exact", "subrep", "same_tier", "has_R1"]].mean()
    return out, es, desc, int(d["stratum"].nunique())


# ---------------------------------------------------------------- RQ3b
def rq3b(proj, attr, hist):
    node_y, pair_y, _ = hist
    rows = []
    funded_y = {fy: set(itertools.chain.from_iterable(g["members"])) for fy, g in proj.groupby("fy")}
    for fy in range(2017, 2026):
        nodes, pairs = window(node_y, fy), window(pair_y, fy)
        strong = Counter()
        for p, c in pairs.items():
            if c >= 2:
                for i in p:
                    strong[i] += 1
        for i, c in nodes.items():
            rows.append(dict(inst_id=i, fy=fy, funded=int(i in funded_y.get(fy, set())),
                             lprior=np.log1p(c), lstrong=np.log1p(strong.get(i, 0)),
                             R2=int(attr["tier"].get(i, "") == "R2"),
                             OTH=int(attr["tier"].get(i, "") == "other academic"),
                             NONAC=int(attr["tier"].get(i, "non-academic") == "non-academic"),
                             epscor=int(bool(attr["epscor"].get(i, False))),
                             msi=int(bool(attr["msi_any"].get(i, False)))))
    d = pd.DataFrame(rows)
    d["post"] = (d["fy"] == 2025).astype(int)
    X = ["lprior", "lstrong", "R2", "OTH", "NONAC", "epscor", "msi"]
    for c in X:
        d["post_" + c] = d["post"] * d[c]
    # linear probability model: active R1 institutions are funded in every year,
    # which separates a logit
    fe = pd.get_dummies(d["fy"], prefix="fy", drop_first=True).astype(float)
    M = sm.add_constant(pd.concat([d[X + ["post_" + c for c in X]], fe], axis=1))
    res = sm.OLS(d["funded"], M).fit(cov_type="cluster",
                                     cov_kwds={"groups": pd.factorize(d["inst_id"])[0]})
    keep = X + ["post_" + c for c in X]
    return pd.DataFrame({"term": keep, "coef": res.params[keep].values, "se": res.bse[keep].values,
                         "p": res.pvalues[keep].values}), len(d)


# ---------------------------------------------------------------- RQ4
def mixing(edges, tier_of, classes):
    idx = {c: j for j, c in enumerate(classes)}
    e = np.zeros((len(classes), len(classes)))
    for mem in edges:
        k = len(mem)
        w = 1.0 / (k - 1)
        for a_, b_ in itertools.combinations(mem, 2):
            i, j = idx[tier_of(a_)], idx[tier_of(b_)]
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
        a_, b_ = E[i], E[j]
        ai, bj = list(a_ - b_), list(b_ - a_)
        if not ai or not bj:
            continue
        pool = ai + bj
        rng.shuffle(pool)
        na = len(ai)
        common = a_ & b_
        E[i] = common | set(pool[:na])
        E[j] = common | set(pool[na:])
    return E


def rq4(proj, attr):
    rng = random.Random(SEED)
    tier4 = lambda i: attr["tier"].get(i, "non-academic")
    tier2 = lambda i: "R1" if attr["tier"].get(i, "") == "R1" else "non-R1"
    rows, qw = [], []
    for fy, g in proj[(proj["k"] >= 2) & proj["fy"].between(2013, 2025)].groupby("fy"):
        edges = list(g["members"])
        e4 = mixing(edges, tier4, TIERS)
        e2 = mixing(edges, tier2, ["R1", "non-R1"])
        r4, r2 = assort(e4), assort(e2)
        cross = np.mean([len({tier4(i) for i in m}) > 1 for m in edges])
        null4, null2 = [], []
        for _ in range(N_NULL):
            E = curveball(edges, rng, 5 * len(edges))
            null4.append(assort(mixing(E, tier4, TIERS)))
            null2.append(assort(mixing(E, tier2, ["R1", "non-R1"])))
        rows.append(dict(fy=fy, n_edges=len(edges), r_tier=r4, r_R1=r2, cross_tier_share=cross,
                         null_mean_tier=np.mean(null4), z_tier=(r4 - np.mean(null4)) / np.std(null4),
                         null_mean_R1=np.mean(null2), z_R1=(r2 - np.mean(null2)) / np.std(null2)))
        for i, a_ in enumerate(TIERS):
            for j, b_ in enumerate(TIERS):
                if j >= i:
                    qw.append(dict(fy=fy, tier_a=a_, tier_b=b_, weight=e4[i, j] if i == j else e4[i, j]))
    df = pd.DataFrame(rows)
    out = pd.DataFrame([its(df, c) for c in ["r_tier", "r_R1", "cross_tier_share", "z_tier", "z_R1"]])
    return df, out, pd.DataFrame(qw)


def main():
    import sys
    rq3_only = "--rq3-only" in sys.argv
    os.makedirs(RES, exist_ok=True)
    inst, attr, proj, a = load()
    L = [f"projects: {len(proj)}; multi-institution hyperedges (inst_id level): {(proj['k'] >= 2).sum()}"]

    if rq3_only:
        hist = build_history(proj)
        r3, es, desc, n_ev = rq3a(proj, attr, hist)
        r3.to_csv(os.path.join(RES, "rq3_rhem.csv"), index=False)
        es.to_csv(os.path.join(RES, "rq3_eventstudy.csv"), index=False)
        r3b, n3b = rq3b(proj, attr, hist)
        r3b.to_csv(os.path.join(RES, "rq3_inst_logit.csv"), index=False)
        L += [f"\nRQ3a RHEM ({n_ev} hyperevents):", r3.round(4).to_string(index=False),
              "\nRQ3a event study (reference FY2024):", es.round(4).to_string(index=False),
              f"\nRQ3b institution LPM ({n3b} inst-years, FY FE):", r3b.round(4).to_string(index=False)]
        with open("step7_rq3_summary.txt", "w") as fh:
            fh.write("\n".join(L) + "\n")
        print("\n".join(L))
        return
    f, fi = rq1b(a, attr)
    f.to_csv(os.path.join(RES, "rq1b_fixed_pop.csv"), index=False)
    L.append("\nRQ1b fixed-population concentration:")
    L.append(f.round(4).to_string(index=False))
    L.append("\nRQ1b interrupted time series:")
    L.append(fi.round(4).to_string(index=False))

    hist = build_history(proj)
    r3, es, desc, n_ev = rq3a(proj, attr, hist)
    r3.to_csv(os.path.join(RES, "rq3_rhem.csv"), index=False)
    es.to_csv(os.path.join(RES, "rq3_eventstudy.csv"), index=False)
    L.append(f"\nRQ3a RHEM (conditional logit, {n_ev} hyperevents FY2016-2025, {K_CTRL} controls each):")
    L.append(r3.round(4).to_string(index=False))
    L.append("\nRQ3a observed hyperevents, mean by FY:")
    L.append(desc.round(3).to_string())
    L.append("\nRQ3a event study (reference FY2024):")
    L.append(es.round(4).to_string(index=False))

    r3b, n3b = rq3b(proj, attr, hist)
    r3b.to_csv(os.path.join(RES, "rq3_inst_logit.csv"), index=False)
    L.append(f"\nRQ3b institution LPM P(funded | active in prior {WIN} FY), {n3b} inst-years, FY FE:")
    L.append(r3b.round(4).to_string(index=False))

    r4, r4i, qw = rq4(proj, attr)
    r4.to_csv(os.path.join(RES, "rq4_by_fy.csv"), index=False)
    r4i.to_csv(os.path.join(RES, "rq4_its.csv"), index=False)
    qw.to_csv(os.path.join(RES, "rq4_quotient_weights.csv"), index=False)
    L.append(f"\nRQ4 tier assortativity by FY (curveball null, {N_NULL} samples):")
    L.append(r4.round(4).to_string(index=False))
    L.append("\nRQ4 interrupted time series:")
    L.append(r4i.round(4).to_string(index=False))

    txt = "\n".join(L)
    with open("step7_summary.txt", "w") as fh:
        fh.write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
