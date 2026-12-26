#!/usr/bin/env python3
"""Step 2 of 8. Clean and parse the harvested NSF awards into one table.

Revision: reads the complete day-by-day harvest (data/raw/api_v3, FY2011-2026);
name-based institution keys use '#' between name and state, so no key can
contain '|', the character that separates project members; program tags
(RUI:, EAGER:, CAREER:, ...) are removed from titles before punctuation is
normalized.

Input : data/raw/api_v3/FY<year>/<yyyy>-<mm>.jsonl.gz   (from Step 1b)
Output: data/processed/awards.parquet (or awards.csv.gz if pyarrow is missing)
          one row per award: ids, FY, dates, amounts, directorate/division,
          program codes, awardee/institution, PI, title, normalized title,
          abstract
        data/processed/institutions.csv
          one row per institution key: name variants, UEI, parent UEI,
          state, award counts
        step2_summary.txt   (diagnostics to upload)
"""
import glob
import gzip
import json
import os
import re
import unicodedata

import pandas as pd

RAW = os.path.join("data", "raw", "api_v3")
PROC = os.path.join("data", "processed")

KEEP = ["id", "date", "startDate", "expDate", "initAmendmentDate", "latestAmendmentDate",
        "estimatedTotalAmt", "fundsObligatedAmt", "transType", "cfdaNumber",
        "dirAbbr", "divAbbr", "orgLongName", "orgLongName2", "orgCodeDir", "orgCodeDiv",
        "progEleCode", "progRefCode", "fundProgramName", "primaryProgram", "managingPec",
        "awardeeName", "ueiNumber", "parentUeiNumber", "awardeeCity", "awardeeStateCode",
        "awardeeCountryCode", "awardeeZipCode", "perfStateCode",
        "pdPIName", "piId", "piFirstName", "piLastName", "coPDPI",
        "title", "abstractText"]

COLLAB_RE = re.compile(r"^\s*(collaborative\s+research|collaborative\s+proposal)\s*[:\-–]\s*",
                       re.I)


def as_text(v):
    if v is None:
        return None
    if isinstance(v, list):
        return "; ".join(str(x).strip() for x in v if x is not None)
    s = str(v).strip()
    return s or None


def norm_name(s):
    if not s:
        return None
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
    s = s.lower().replace("&", " and ")
    s = re.sub(r"\bthe\b", " ", s)
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


# program tags written in capitals before a colon, e.g. "RUI:", "EAGER:",
# "CAREER: RUI:", "NSF-BSF:", "US-Ireland R&D Partnership:" is left alone
TAG_RE = re.compile(r"^\s*((?:[A-Z0-9][A-Z0-9&/\-]{1,14})\s*:\s*)+")


def norm_title(t):
    if not t:
        return None
    t = COLLAB_RE.sub("", t)
    t = TAG_RE.sub("", t)
    t = unicodedata.normalize("NFKD", t).encode("ascii", "ignore").decode().lower()
    t = re.sub(r"[^a-z0-9 ]+", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def fy_of(d):
    if pd.isna(d):
        return pd.NA
    return d.year + 1 if d.month >= 10 else d.year


def load():
    rows = []
    files = sorted(glob.glob(os.path.join(RAW, "FY*", "*.jsonl.gz")))
    for p in files:
        harvest_fy = int(os.path.basename(os.path.dirname(p))[2:])
        with gzip.open(p, "rt", encoding="utf-8") as f:
            for line in f:
                a = json.loads(line)
                r = {k: as_text(a.get(k)) for k in KEEP}
                r["harvest_fy"] = harvest_fy
                rows.append(r)
    return pd.DataFrame(rows), len(files)


def main():
    os.makedirs(PROC, exist_ok=True)
    df, nfiles = load()
    n_raw = len(df)

    for c in ["date", "startDate", "expDate", "initAmendmentDate", "latestAmendmentDate"]:
        df[c] = pd.to_datetime(df[c], format="%m/%d/%Y", errors="coerce")
    for c in ["estimatedTotalAmt", "fundsObligatedAmt"]:
        df[c] = pd.to_numeric(df[c].str.replace(r"[,$]", "", regex=True), errors="coerce")

    # one row per award (latest amendment wins)
    df = (df.sort_values("latestAmendmentDate")
            .drop_duplicates("id", keep="last")
            .reset_index(drop=True))

    df["fy"] = df["date"].map(fy_of).astype("Int64")
    for c in ["dirAbbr", "divAbbr", "orgLongName", "orgLongName2", "awardeeName",
              "awardeeStateCode", "ueiNumber", "parentUeiNumber", "transType"]:
        df[c] = df[c].str.strip()
    df["is_collab_title"] = df["title"].fillna("").str.match(COLLAB_RE)
    df["title_norm"] = df["title"].map(norm_title)
    df["inst_name_norm"] = df["awardeeName"].map(norm_name)
    # institution key: UEI when present, otherwise normalized name + state
    df["inst_key"] = df["ueiNumber"].where(
        df["ueiNumber"].notna() & (df["ueiNumber"] != ""),
        "NAME:" + df["inst_name_norm"].fillna("") + "#" + df["awardeeStateCode"].fillna(""))
    assert not df["inst_key"].str.contains("|", regex=False).any(), "institution key contains '|'"
    df["is_us"] = df["awardeeCountryCode"].fillna("US").str.upper().isin(["US", "USA"])

    try:
        out = os.path.join(PROC, "awards.parquet")
        df.to_parquet(out, index=False)
    except Exception:
        out = os.path.join(PROC, "awards.csv.gz")
        df.to_csv(out, index=False, compression="gzip")

    inst = (df.groupby("inst_key")
              .agg(name=("awardeeName", lambda s: s.mode().iat[0] if s.notna().any() else None),
                   name_variants=("awardeeName", lambda s: " | ".join(sorted(set(s.dropna())))[:500]),
                   uei=("ueiNumber", "first"),
                   parent_uei=("parentUeiNumber", lambda s: s.mode().iat[0] if s.notna().any() else None),
                   state=("awardeeStateCode", lambda s: s.mode().iat[0] if s.notna().any() else None),
                   n_awards=("id", "size"),
                   n_awards_2025=("fy", lambda s: int((s == 2025).sum())),
                   n_awards_2026=("fy", lambda s: int((s == 2026).sum())),
                   first_fy=("fy", "min"), last_fy=("fy", "max"))
              .reset_index()
              .sort_values("n_awards", ascending=False))
    inst.to_csv(os.path.join(PROC, "institutions.csv"), index=False)

    # diagnostics
    L = []
    L.append(f"files read: {nfiles}; raw rows: {n_raw}; unique awards: {len(df)}")
    L.append(f"output: {out}")
    L.append(f"FY mismatch (date-based FY != harvest FY): {(df['fy'] != df['harvest_fy']).sum()}")
    L.append(f"missing date: {df['date'].isna().sum()}; missing estimatedTotalAmt: "
             f"{df['estimatedTotalAmt'].isna().sum()}; missing dirAbbr: {df['dirAbbr'].isna().sum()}")
    L.append(f"non-US awardees: {(~df['is_us']).sum()}")
    L.append(f"institution keys: {len(inst)} (UEI-based: {(~inst['inst_key'].str.startswith('NAME:')).sum()})")
    L.append("\nPer FY:")
    g = df.groupby("fy").agg(n=("id", "size"),
                             collab=("is_collab_title", "sum"),
                             est_total_musd=("estimatedTotalAmt", lambda s: round(s.sum() / 1e6)),
                             missing_uei=("ueiNumber", lambda s: int(s.isna().sum())),
                             n_inst=("inst_key", "nunique"))
    L.append(g.to_string())
    L.append("\nTransaction types:")
    L.append(df["transType"].value_counts(dropna=False).to_string())
    L.append("\nDirectorate x FY (award counts):")
    L.append(pd.crosstab(df["dirAbbr"].fillna("NA"), df["fy"]).to_string())
    L.append("\nTop 25 institutions:")
    L.append(inst.head(25)[["inst_key", "name", "state", "n_awards", "n_awards_2025"]].to_string(index=False))
    tagged = df["title"].fillna("").map(lambda t: bool(TAG_RE.match(COLLAB_RE.sub("", t))))
    L.append(f"\ntitles with program tags removed: {int(tagged.sum())}")
    L.append(df.loc[tagged, "title"].head(8).to_string())
    L.append("\nExample collaborative title groups (normalized title, n awards):")
    cg = (df[df["is_collab_title"]].groupby("title_norm").size().sort_values(ascending=False))
    L.append(cg.head(10).to_string())
    L.append(f"\nCollaborative title groups: {len(cg)}; size distribution:")
    L.append(cg.value_counts().sort_index().head(15).to_string())

    txt = "\n".join(L)
    with open("step2_summary.txt", "w") as f:
        f.write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
