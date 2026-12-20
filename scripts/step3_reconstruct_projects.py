#!/usr/bin/env python3
"""Step 3 of 8. Reconstruct projects as hyperedges on institutions.

Input : data/processed/awards.parquet (or awards.csv.gz)   (from Step 2)
Rules :
  1. Analysis sample: US awardees; Standard Grant, Continuing Grant,
     Cooperative Agreement; research directorates
     (BIO, CISE, EDU, ENG, GEO, MPS, SBE, TIP, OD).
  2. Institution keys: a name-based key (no UEI) is merged into the UEI key
     that carries the same normalized name and state (most frequent UEI if
     several).
  3. Collaborative projects: awards titled "Collaborative Research: ..."
     are linked when they share the normalized title (program tags such as
     RUI:/EAGER: removed) OR the same abstract opening, and their start
     dates chain within GAP_DAYS; connected components are projects. A
     longer gap starts a new project (repeat competitions under one title).
     Before this, transfers/continuations are removed: an award whose
     abstract repeats that of an award starting > GAP_DAYS earlier (typically
     a PI moving to another institution) is not a new funding decision.
     Every other award is a single-institution project.
  4. A project's fiscal year is that of its earliest award; its hyperedge is
     the set of distinct institutions on its awards.

Output: data/processed/awards_analysis.parquet   awards + inst_key_c + project_id
        data/processed/projects.parquet           one row per project (hyperedge)
        data/processed/institutions_c.csv         consolidated institutions
        step3_summary.txt                         diagnostics to upload
"""
import os
import re

import pandas as pd

PROC = os.path.join("data", "processed")
GAP_DAYS = 365
MAX_KEY_GROUP = 40
TYPES = {"Standard Grant", "Continuing Grant", "Cooperative Agreement"}
DIRS = {"BIO", "CISE", "EDU", "ENG", "GEO", "MPS", "SBE", "TIP", "OD"}


def read_awards():
    p = os.path.join(PROC, "awards.parquet")
    if os.path.exists(p):
        return pd.read_parquet(p)
    return pd.read_csv(os.path.join(PROC, "awards.csv.gz"),
                       parse_dates=["date", "startDate", "expDate",
                                    "initAmendmentDate", "latestAmendmentDate"],
                       dtype={"id": str, "ueiNumber": str, "parentUeiNumber": str})


def save(df, name):
    try:
        df.to_parquet(os.path.join(PROC, name + ".parquet"), index=False)
        return name + ".parquet"
    except Exception:
        df.to_csv(os.path.join(PROC, name + ".csv.gz"), index=False, compression="gzip")
        return name + ".csv.gz"


def consolidate_institutions(df):
    has_uei = df["ueiNumber"].notna() & (df["ueiNumber"].astype(str).str.len() > 0)
    ref = (df[has_uei].groupby(["inst_name_norm", "awardeeStateCode", "ueiNumber"])
             .size().reset_index(name="n")
             .sort_values("n", ascending=False)
             .drop_duplicates(["inst_name_norm", "awardeeStateCode"]))
    m = dict(zip(zip(ref["inst_name_norm"], ref["awardeeStateCode"]), ref["ueiNumber"]))
    key = df["inst_key"].copy()
    name_based = key.str.startswith("NAME:")
    mapped = [m.get((n, s)) for n, s in zip(df.loc[name_based, "inst_name_norm"],
                                            df.loc[name_based, "awardeeStateCode"])]
    mapped = pd.Series(mapped, index=df.index[name_based])
    key.loc[mapped.dropna().index] = mapped.dropna()
    return key, int(name_based.sum()), int(mapped.notna().sum())


def abstract_key(s):
    if not isinstance(s, str):
        return None
    t = re.sub(r"[^a-z0-9]+", "", s.lower())[:600]
    return t if len(t) >= 200 else None


def title_key(s):
    if not isinstance(s, str) or not s:
        return None
    # drop program tags left after "Collaborative Research:" (RUI:, EAGER:, ...)
    t = re.sub(r"^((?:[a-z0-9\-]{2,12}\s*){1,2}:\s*)+", "", s)
    return t.strip() or None


class UF:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, i):
        while self.p[i] != i:
            self.p[i] = self.p[self.p[i]]
            i = self.p[i]
        return i

    def union(self, i, j):
        a, b = self.find(i), self.find(j)
        if a != b:
            self.p[b] = a


def link_by(c, key, uf):
    """Link awards sharing `key` whose start dates chain within GAP_DAYS."""
    s = c[c[key].notna()].sort_values([key, "t0"])
    sizes = s.groupby(key)[key].transform("size")
    s = s[sizes <= MAX_KEY_GROUP]            # skip template abstracts/titles
    prev_k, prev_i, prev_t = None, None, None
    for k, i, t in zip(s[key], s["pos"], s["t0"]):
        if k == prev_k and (t - prev_t).days <= GAP_DAYS:
            uf.union(prev_i, i)
        prev_k, prev_i, prev_t = k, i, t


def flag_transfers(df):
    """An award whose abstract repeats that of an earlier award starting more
    than GAP_DAYS before it is a transfer/continuation (e.g. a PI moving to a
    new institution), not a new funding decision."""
    t0 = df["startDate"].fillna(df["date"])
    k = df["abstractText"].map(abstract_key)
    s = pd.DataFrame({"k": k, "t0": t0}).dropna()
    sizes = s.groupby("k")["k"].transform("size")
    s = s[sizes <= MAX_KEY_GROUP]
    first = s.groupby("k")["t0"].transform("min")
    is_tr = (s["t0"] - first).dt.days > GAP_DAYS
    out = pd.Series(False, index=df.index)
    out.loc[is_tr.index] = is_tr
    return out


def build_projects(df):
    df = df.copy()
    df["project_id"] = "S:" + df["id"].astype(str)
    c = df[df["is_collab_title"]].copy()
    c["t0"] = c["startDate"].fillna(c["date"])
    c["pos"] = range(len(c))
    c["k_title"] = c["title_norm"].map(title_key)
    c["k_abs"] = c["abstractText"].map(abstract_key)
    uf = UF(len(c))
    link_by(c, "k_title", uf)
    link_by(c, "k_abs", uf)
    c["cluster"] = [uf.find(i) for i in c["pos"]]
    df.loc[c.index, "project_id"] = "C:" + c["cluster"].astype(str)
    return df


def main():
    a = read_awards()
    n0 = len(a)
    a = a[a["is_us"] & a["transType"].isin(TYPES) & a["dirAbbr"].isin(DIRS)].copy()
    n1 = len(a)

    a["inst_key_c"], n_name, n_merged = consolidate_institutions(a)
    a["is_transfer"] = flag_transfers(a)
    tr_by_fy = a.groupby("fy")["is_transfer"].sum()
    n_tr = int(a["is_transfer"].sum())
    a = a[~a["is_transfer"]].copy()
    a = build_projects(a)
    out_a = save(a, "awards_analysis")

    g = a.groupby("project_id")
    proj = pd.DataFrame({
        "fy": g["fy"].min(),
        "start": g["startDate"].min(),
        "n_awards": g.size(),
        "n_inst": g["inst_key_c"].nunique(),
        "inst_keys": g["inst_key_c"].agg(lambda s: "|".join(sorted(set(s)))),
        "amount_est": g["estimatedTotalAmt"].sum(),
        "dir": g["dirAbbr"].agg(lambda s: s.mode().iat[0]),
        "div": g["divAbbr"].agg(lambda s: s.mode().iat[0] if s.notna().any() else None),
        "n_dirs": g["dirAbbr"].nunique(),
        "title": g["title"].first(),
        "collab": g["is_collab_title"].max(),
    }).reset_index()
    out_p = save(proj, "projects")

    inst = (a.groupby("inst_key_c")
              .agg(name=("awardeeName", lambda s: s.mode().iat[0]),
                   state=("awardeeStateCode", lambda s: s.mode().iat[0] if s.notna().any() else None),
                   uei=("ueiNumber", lambda s: s.dropna().iat[0] if s.notna().any() else None),
                   parent_uei=("parentUeiNumber", lambda s: s.mode().iat[0] if s.notna().any() else None),
                   n_awards=("id", "size"),
                   first_fy=("fy", "min"), last_fy=("fy", "max"))
              .reset_index().sort_values("n_awards", ascending=False))
    inst.to_csv(os.path.join(PROC, "institutions_c.csv"), index=False)

    L = [f"awards in: {n0}; analysis sample: {n1}",
         f"transfers/continuations removed (same abstract as an award starting >{GAP_DAYS} days earlier): {n_tr}",
         "transfers by FY: " + ", ".join(f"{int(k)}:{int(v)}" for k, v in tr_by_fy.items()),
         f"name-based institution rows: {n_name}; merged into UEI keys: {n_merged}",
         f"institutions before: {a['inst_key'].nunique()}; after: {a['inst_key_c'].nunique()}",
         f"outputs: {out_a}, {out_p}, institutions_c.csv",
         f"projects: {len(proj)}; collaborative clusters: {int(proj['collab'].sum())}"]
    cp = proj[proj["collab"]]
    L.append(f"collaborative clusters with 1 institution: {(cp['n_inst'] == 1).sum()} "
             f"({(cp['n_inst'] == 1).mean():.1%}); spanning >1 directorate: {(cp['n_dirs'] > 1).sum()}")
    L.append("\nCollaborative cluster size (institutions):")
    L.append(cp["n_inst"].value_counts().sort_index().head(15).to_string())
    L.append("\nPer FY (projects):")
    t = proj.groupby("fy").agg(projects=("project_id", "size"),
                               multi_inst=("n_inst", lambda s: int((s > 1).sum())),
                               mean_size_multi=("n_inst", lambda s: round(s[s > 1].mean(), 2)),
                               amount_musd=("amount_est", lambda s: round(s.sum() / 1e6)))
    t["share_multi"] = (t["multi_inst"] / t["projects"]).round(3)
    t["active_inst"] = a.groupby("fy")["inst_key_c"].nunique()
    L.append(t.to_string())
    L.append("\nLargest collaborative clusters:")
    L.append(cp.sort_values("n_inst", ascending=False)
               .head(10)[["fy", "n_awards", "n_inst", "dir", "title"]].to_string(index=False))
    L.append("\nTitles split into >1 project by the start-date gap rule:")
    sp = cp.assign(tn=cp["title"]).groupby("tn").size()
    L.append(f"{int((sp > 1).sum())} titles")

    txt = "\n".join(L)
    with open("step3_summary.txt", "w") as f:
        f.write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
