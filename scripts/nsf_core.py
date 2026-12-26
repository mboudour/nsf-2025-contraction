"""Shared loading and history utilities for the revised analyses (Steps 6-8).

Institutions are analysis units inst_id (IPEDS campus when matched, else the
NSF institution key). An institution "receives a new award" in fiscal year t
when one of its own awards has fiscal year t (the award's own date, never the
project's earliest year). Collaboration ties come from multi-institution
projects; a project enters the history before year t only when every one of
its awards was made before t.
"""
import itertools
import os
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

TIERS = ["R1", "R2", "other academic", "non-academic"]
ACAD = ["R1", "R2", "other academic"]


COLS = ["id", "date", "fy", "dirAbbr", "divAbbr", "inst_key_c", "project_id", "estimatedTotalAmt",
        "fundProgramName", "transType", "fundsObligatedAmt", "awardeeStateCode"]


def read(proc, name, columns=None):
    p = os.path.join(proc, name + ".parquet")
    if os.path.exists(p):
        return pd.read_parquet(p, columns=columns)
    return pd.read_csv(os.path.join(proc, name + ".csv.gz"), dtype={"id": str})


def load(proc="data/processed", strict_map=False, drop_epscor_prog=False):
    a = read(proc, "awards_analysis", COLS)
    inst = pd.read_csv(os.path.join(proc, "institutions_class.csv"), dtype={"inst_key_c": str})
    t = read(proc, "award_topics")
    a["id"] = a["id"].astype(str).str.zfill(7)
    t["id"] = t["id"].astype(str).str.zfill(7)
    a = a.merge(t[["id", "priority_sensitive", "terminated", "topic"]], on="id", how="left")
    a = a.merge(inst[["inst_key_c", "inst_id", "tier", "msi_any", "epscor", "match_ambiguous",
                      "hbcu", "tribal", "hsi", "pbi", "nasnti"]],
                on="inst_key_c", how="left")
    for c in ["priority_sensitive", "terminated"]:
        a[c] = a[c].astype(float)
    a["inst_id"] = a["inst_id"].fillna(a["inst_key_c"])
    a["tier"] = a["tier"].fillna("non-academic")
    if strict_map:
        a = a[~a["match_ambiguous"].fillna(False).astype(bool)].copy()
    if drop_epscor_prog:
        a = a[~a["fundProgramName"].fillna("").str.contains("EPSCoR", case=False)].copy()
    a["amt_m"] = a["estimatedTotalAmt"].fillna(0) / 1e6
    a["date"] = pd.to_datetime(a["date"])
    a["febsep"] = a["date"].dt.month.between(2, 9)
    attr = (a.drop_duplicates("inst_id").set_index("inst_id")
              [["tier", "msi_any", "epscor", "hbcu", "tribal", "hsi", "pbi", "nasnti"]])
    for c in ["msi_any", "epscor", "hbcu", "tribal", "hsi", "pbi", "nasnti"]:
        attr[c] = attr[c].fillna(False).astype(bool)
    # projects at inst_id level with the fiscal years of their awards
    g = a.groupby("project_id")
    proj = pd.DataFrame({
        "fy": g["fy"].min(), "fy_max": g["fy"].max(),
        "members": g["inst_id"].agg(lambda s: frozenset(s)),
        "dir": g["dirAbbr"].agg(lambda s: s.mode().iat[0]),
    }).reset_index()
    proj["k"] = proj["members"].map(len)
    return a, attr, proj


class History:
    """Per-year counters; window(t, w) sums years t-w .. t-1."""

    def __init__(self, a, proj):
        self.awards = defaultdict(Counter)       # fy -> inst -> n awards
        self.div = defaultdict(lambda: defaultdict(set))   # fy -> inst -> divisions
        for fy, i, d in zip(a["fy"], a["inst_id"], a["divAbbr"].fillna("NA")):
            self.awards[fy][i] += 1
            self.div[fy][i].add(d)
        self.collab_aw = defaultdict(Counter)
        multi = set(proj.loc[proj["k"] >= 2, "project_id"])
        sub = a[a["project_id"].isin(multi)]
        for fy, i in zip(sub["fy"], sub["inst_id"]):
            self.collab_aw[fy][i] += 1
        # ties keyed by the year in which the project is complete (fy_max)
        self.pairs = defaultdict(Counter)
        self.sets = defaultdict(Counter)
        ev = proj[proj["k"] >= 2]
        for fy, mem in zip(ev["fy_max"], ev["members"]):
            self.sets[fy][mem] += 1
            self.pairs[fy].update(frozenset(p) for p in itertools.combinations(sorted(mem), 2))

    @staticmethod
    def _sum(d, t, w):
        c = Counter()
        for y in range(t - w, t):
            c.update(d.get(y, {}))
        return c

    def window(self, t, w):
        aw = self._sum(self.awards, t, w)
        ca = self._sum(self.collab_aw, t, w)
        pairs = self._sum(self.pairs, t, w)
        sets = self._sum(self.sets, t, w)
        years = Counter()
        last = {}
        divs = defaultdict(set)
        for y in range(t - w, t):
            for i in self.awards.get(y, {}):
                years[i] += 1
                last[i] = y
            for i, ds in self.div.get(y, {}).items():
                divs[i] |= ds
        strong, distinct = Counter(), Counter()
        for p, c in pairs.items():
            for i in p:
                distinct[i] += 1
                if c >= 2:
                    strong[i] += 1
        return dict(aw=aw, collab=ca, pairs=pairs, sets=sets, years=years, last=last,
                    divs=divs, strong=strong, distinct=distinct)


def gini(x):
    x = np.sort(np.asarray(x, float))
    n = len(x)
    if n == 0 or x.sum() == 0:
        return np.nan
    return (2 * np.sum(np.arange(1, n + 1) * x) / (n * x.sum())) - (n + 1) / n


def lincom(params, cov, names):
    """Sum of coefficients `names` with its standard error."""
    idx = [list(params.index).index(n) for n in names]
    v = np.zeros(len(params))
    v[idx] = 1.0
    est = float(v @ params.values)
    se = float(np.sqrt(v @ np.asarray(cov) @ v))
    return est, se
