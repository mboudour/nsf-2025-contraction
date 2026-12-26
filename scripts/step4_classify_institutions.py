#!/usr/bin/env python3
"""Step 4 of 8. Classify institutions: Carnegie tier, control, MSI status, EPSCoR.

Sources (downloaded once to data/external/):
  IPEDS HD2023  (institution directory: name, aliases, state, control,
                 Carnegie 2021 basic class C21BASIC, HBCU, Tribal flags)
  IPEDS EF2023A (fall enrollment by race/ethnicity) -> enrollment-based MSI
                 designations using the statutory thresholds on undergraduate
                 enrollment: HSI >= 25% Hispanic, PBI >= 40% Black,
                 AANAPISI >= 10% Asian + NHPI, NASNTI >= 10% AIAN.
  EPSCoR: the 28 jurisdictions whose eligibility the CHIPS and Science Act
          froze through FY2027 (25 states + GU, PR, VI).

Matching NSF awardees to IPEDS: normalized name + state, exact on name or
IPEDS alias first; then the IPEDS base name without its campus suffix (largest
campus by enrollment); then fuzzy within state, same first word, token-set and
token-sort similarity >= 92.
Unmatched awardees are non-academic organizations (companies, museums,
nonprofits, federal labs) or institutions IPEDS does not list.

Tier: R1 (C21BASIC 15), R2 (16), other academic, non-academic.
Revision: an unmatched awardee whose name marks it as a college or
university is classed as other academic and flagged academic_unresolved
(it is not silently counted as non-academic). Matches made through the
largest-campus or fuzzy rules are flagged match_ambiguous; strict-mapping
sensitivity runs drop flagged units.

Input : data/processed/institutions_c.csv, awards_analysis.parquet (Step 3)
Output: data/processed/institutions_class.csv
        step4_summary.txt   (diagnostics to upload)
"""
import io
import os
import re
import unicodedata
import urllib.request
import zipfile

import pandas as pd

try:
    from rapidfuzz import fuzz, process
    HAVE_RF = True
except ImportError:
    import difflib
    HAVE_RF = False

PROC = os.path.join("data", "processed")
EXT = os.path.join("data", "external")
URLS = {
    "HD2023": "https://nces.ed.gov/ipeds/datacenter/data/HD2023.zip",
    "EF2023A": "https://nces.ed.gov/ipeds/datacenter/data/EF2023A.zip",
}
UA = {"User-Agent": "Mozilla/5.0 (research; Moses.Boudourides@northwestern.edu)"}
EPSCOR = {"AL", "AK", "AR", "DE", "GU", "HI", "ID", "IA", "KS", "KY", "LA", "ME",
          "MS", "MT", "NE", "NV", "NH", "NM", "ND", "OK", "PR", "RI", "SC", "SD",
          "VI", "VT", "WV", "WY"}
FUZZ_MIN = 92

# NSF legal names that normalization cannot bring to the IPEDS name
ALIAS = {
    "georgia technology": "georgia institute of technology",
    "harvard college": "harvard university",
    "stanford junior university": "stanford university",
    "william marsh rice university": "rice university",
    "massachusetts institute of technology": "massachusetts institute of technology",
    "university of pennsylvania": "university of pennsylvania",
    "pennsylvania state university university park": "pennsylvania state university",
    "university of michigan ann arbor": "university of michigan ann arbor",
    "ohio state university": "ohio state university",
    "university of minnesota twin cities": "university of minnesota twin cities",
    "university of illinois at urbana champaign": "university of illinois urbana champaign",
    "texas a and m engineering experiment station": "texas a and m university college station",
    "texas a and m research foundation": "texas a and m university college station",
    "university of maryland college park": "university of maryland college park",
    "arizona state university": "arizona state university immersion",
    "university of colorado at boulder": "university of colorado boulder",
    "university of texas at austin": "university of texas at austin",
    "virginia polytechnic institute and state university": "virginia polytechnic institute and state university",
    "rutgers university new brunswick": "rutgers university new brunswick",
    "university of washington": "university of washington seattle",
    "university of wisconsin madison": "university of wisconsin madison",
    "suny at binghamton": "binghamton university",
    "university at monterey bay": "california state university monterey bay",
    "texas a and m agrilife": "texas a and m university college station",
    "chico state enterprises": "california state university chico",
    "university enterprises at csusb": "california state university san bernardino",
    "university enterprises": "california state university sacramento",
    "suny at stony brook": "stony brook university",
    "suny at buffalo": "university at buffalo",
    "university of kansas center for": "university of kansas",
    "university of oregon eugene": "university of oregon",
    "university of california san diego scripps inst of oceanography": "university of california san diego",
    "university of alabama tuscaloosa": "university of alabama",
    "nshe obo university of nevada reno": "university of nevada reno",
    "northwestern university at chicago": "northwestern university",
    "north carolina agricultural and technical state university": "north carolina a and t state university",
    "university of vermont and state agricultural college": "university of vermont",
    "college of william and mary": "william and mary",
    "north dakota state university fargo": "north dakota state university",
    "california polytechnic state university": "california polytechnic state university san luis obispo",
    "university northridge": "california state university northridge",
    "csu fullerton auxiliary services": "california state university fullerton",
    "university of colorado at denver downtown": "university of colorado denver anschutz medical",
    "kennesaw state university research and service": "kennesaw state university",
    "georgia southern university research and service": "georgia southern university",
    "california state l a university auxiliary services": "california state university los angeles",
    "cal poly pomona": "california state polytechnic university pomona",
    "texas a and m": "texas a and m university college station",
    "university of colorado at denver": "university of colorado denver anschutz medical",
    "college of william and mary virginia institute of marine science": "william and mary",
    "lsu new orleans": "university of new orleans",
    "research of city university of new york lehman": "cuny lehman college",
    "university south carolina": "university of south carolina columbia",
    "washington university": "washington university in st louis",
}

DROP = [r"\bthe\b", r"\bregents of\b", r"\bboard of regents\b", r"\bboard of trustees of\b",
        r"\btrustees of\b", r"\bboard of trustees\b", r"\bpresident and fellows of\b", r"\bleland\b",
        r"\bcorporation\b", r"\bcorp\b", r"\binc\b", r"\bincorporated\b",
        r"\bmain campus\b", r"\bcampus\b", r"\bfoundation\b"]


def norm(s):
    if not isinstance(s, str):
        return ""
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    s = s.replace("&", " and ")
    s = re.sub(r"\buniv\b\.?", "university", s)
    s = re.sub(r"\bst\b\.?", "state", s) if re.search(r"\bst\b\.? univ", s) else s
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    s = re.sub(r"\bsaint\b", "st", s)
    s = re.sub(r"\bmount\b", "mt", s)
    s = re.sub(r"\btech\b", "technology", s)
    for d in DROP:
        s = re.sub(d, " ", s)
    s = re.sub(r"\bresearch\b$", " ", s.strip())
    return re.sub(r"\s+", " ", s).strip()


def fetch(name):
    os.makedirs(EXT, exist_ok=True)
    zpath = os.path.join(EXT, name + ".zip")
    if not os.path.exists(zpath):
        print("downloading", URLS[name])
        req = urllib.request.Request(URLS[name], headers=UA)
        with urllib.request.urlopen(req, timeout=300) as r, open(zpath, "wb") as f:
            f.write(r.read())
    with zipfile.ZipFile(zpath) as z:
        csvs = [n for n in z.namelist() if n.lower().endswith(".csv")]
        main = sorted(csvs, key=lambda n: ("_rv" in n.lower(), len(n)))[-1]  # prefer revised
        with z.open(main) as f:
            df = pd.read_csv(io.TextIOWrapper(f, encoding="latin-1"), low_memory=False)
    # drop a UTF-8 byte-order mark read as latin-1 (shows up as "ï»¿UNITID")
    df.columns = [re.sub(r"^(\ufeff|ï»¿)", "", c.strip()).upper() for c in df.columns]
    return df


def load_ipeds():
    hd = fetch("HD2023")
    ccol = sorted([c for c in hd.columns if re.fullmatch(r"C\d\dBASIC", c)])[-1]
    hd = hd[["UNITID", "INSTNM", "IALIAS", "STABBR", "CONTROL", "HBCU", "TRIBAL", ccol]].rename(
        columns={ccol: "CBASIC"})
    ef = fetch("EF2023A")
    lev = 2 if (ef["EFALEVEL"] == 2).any() else 1
    ef = ef[ef["EFALEVEL"] == lev].set_index("UNITID")
    tot = ef["EFTOTLT"].replace(0, pd.NA)
    msi = pd.DataFrame({
        "hsi": ef["EFHISPT"] / tot >= 0.25,
        "pbi": ef["EFBKAAT"] / tot >= 0.40,
        "aanapisi": (ef["EFASIAT"] + ef["EFNHPIT"]) / tot >= 0.10,
        "nasnti": ef["EFAIANT"] / tot >= 0.10,
        "ug_enroll": ef["EFTOTLT"],
    }).fillna(False).reset_index()
    hd = hd.merge(msi, on="UNITID", how="left")
    hd["n_name"] = hd["INSTNM"].map(norm)
    return hd, ccol


def build_index(hd):
    rows = []
    for _, r in hd.iterrows():
        rows.append((r["n_name"], r["STABBR"], r["UNITID"]))
        if isinstance(r["IALIAS"], str):
            for al in re.split(r"[|,;]", r["IALIAS"]):
                n = norm(al)
                if len(n) >= 6:
                    rows.append((n, r["STABBR"], r["UNITID"]))
    idx = pd.DataFrame(rows, columns=["n", "st", "unitid"]).drop_duplicates(["n", "st"])
    exact = {(n, s): u for n, s, u in zip(idx["n"], idx["st"], idx["unitid"])}
    by_state = {s: g for s, g in idx.groupby("st")}
    # base names: IPEDS "Name-Campus", "Name at City", "Name in City" -> "Name";
    # when several campuses share a base, take the largest by enrollment
    b = []
    for nm, st, u, en in zip(hd["INSTNM"], hd["STABBR"], hd["UNITID"], hd["ug_enroll"].fillna(0)):
        for base in {nm.rsplit("-", 1)[0], re.split(r" at | in ", nm)[0]}:
            nb = norm(base)
            if nb and nb != norm(nm):
                b.append((nb, st, u, en))
    bdf = (pd.DataFrame(b, columns=["n", "st", "unitid", "en"])
             .sort_values("en", ascending=False).drop_duplicates(["n", "st"]))
    base = {(n, s): u for n, s, u in zip(bdf["n"], bdf["st"], bdf["unitid"])}
    return exact, by_state, base


def strict(a, b, **kw):
    """Both token-set and token-sort similarity must be high: token-set alone
    accepts a name that is merely contained in another (Siena -> Iona)."""
    return min(fuzz.token_set_ratio(a, b), fuzz.token_sort_ratio(a, b))


def best_fuzzy(n, cand):
    # candidates must share the first word (rejects Strayer for North Carolina State)
    first = n.split()[0] if n else ""
    cand = cand[cand["n"].str.split().str[0] == first]
    if cand.empty:
        return None, 0
    names = cand["n"].tolist()
    if HAVE_RF:
        m = process.extractOne(n, names, scorer=strict)
        if m is None:
            return None, 0
        return cand["unitid"].iat[m[2]], m[1]
    best, bu = 0, None
    for nm, u in zip(names, cand["unitid"]):
        sc = 100 * difflib.SequenceMatcher(None, n, nm).ratio()
        if sc > best:
            best, bu = sc, u
    return bu, best


def main():
    inst = pd.read_csv(os.path.join(PROC, "institutions_c.csv"), dtype={"inst_key_c": str})
    hd, ccol = load_ipeds()
    exact, by_state, base = build_index(hd)
    hdx = hd.set_index("UNITID")

    out = []
    for _, r in inst.iterrows():
        n, st = norm(r["name"]), r["state"]
        n_al = ALIAS.get(n, n)
        u, method, score = exact.get((n_al, st)), "exact", 100.0
        if u is None and n_al != n:
            u = exact.get((n, st))
        if u is None:
            u = base.get((n_al, st)) or base.get((n, st))
            method = "base" if u is not None else method
        if u is None and st in by_state and len(n) >= 6:
            u, score = best_fuzzy(n_al, by_state[st])
            method = "fuzzy"
            if score < FUZZ_MIN:
                u, method = None, "none"
        if u is None:
            method, score = "none", 0.0
        out.append((r["inst_key_c"], u, method, round(float(score), 1)))
    m = pd.DataFrame(out, columns=["inst_key_c", "unitid", "match_method", "match_score"])
    df = inst.merge(m, on="inst_key_c")

    cols = ["INSTNM", "CONTROL", "HBCU", "TRIBAL", "CBASIC", "hsi", "pbi", "aanapisi", "nasnti"]
    df = df.join(hdx[cols], on="unitid")
    df["carnegie_basic"] = df["CBASIC"]
    df["tier"] = "non-academic"
    df.loc[df["unitid"].notna(), "tier"] = "other academic"
    df.loc[df["CBASIC"] == 15, "tier"] = "R1"
    df.loc[df["CBASIC"] == 16, "tier"] = "R2"
    acad_re = (r"\b(?:university|college|community college|institute of technology|polytechnic|"
               r"school of mines|cuny|suny|seminary|academy of art)\b")
    nm = df["name"].fillna("").str.lower()
    unres = df["unitid"].isna() & nm.str.contains(acad_re, regex=True) & \
        ~nm.str.contains(r"\b(?:foundation|corporation|corp|inc|llc|press)\b", regex=True)
    df["academic_unresolved"] = unres
    df.loc[unres, "tier"] = "other academic"
    df["match_ambiguous"] = df["match_method"].isin(["base", "fuzzy"]) | unres
    df["control"] = df["CONTROL"].map({1: "public", 2: "private nonprofit", 3: "private for-profit"})
    df["hbcu"] = df["HBCU"] == 1
    df["tribal"] = df["TRIBAL"] == 1
    for c in ["hsi", "pbi", "aanapisi", "nasnti"]:
        df[c] = df[c].fillna(False).astype(bool)
    # AANAPISI by enrollment share alone flags most large research universities
    # (statutory eligibility also needs low-income criteria), so it is kept as
    # a column but excluded from msi_any.
    df["msi_any"] = df[["hbcu", "tribal", "hsi", "pbi", "nasnti"]].any(axis=1)
    df["epscor"] = df["state"].isin(EPSCOR)
    # analysis unit: the IPEDS campus when matched (several NSF keys can map to
    # one university), otherwise the NSF institution key
    df["inst_id"] = df["unitid"].apply(lambda u: f"U{int(u)}" if pd.notna(u) else None)
    df["inst_id"] = df["inst_id"].fillna(df["inst_key_c"])
    keep = ["inst_key_c", "inst_id", "name", "state", "uei", "parent_uei", "n_awards", "first_fy", "last_fy",
            "unitid", "INSTNM", "match_method", "match_score", "carnegie_basic", "tier", "control",
            "hbcu", "tribal", "hsi", "pbi", "aanapisi", "nasnti", "msi_any", "epscor", "academic_unresolved", "match_ambiguous"]
    df = df[keep].rename(columns={"INSTNM": "ipeds_name"})
    df.to_csv(os.path.join(PROC, "institutions_class.csv"), index=False)

    # diagnostics
    L = [f"analysis units (inst_id): {df['inst_id'].nunique()}; R1 units: {df.loc[df.tier == 'R1', 'inst_id'].nunique()}",
         f"institutions: {len(df)}; Carnegie column used: {ccol}; fuzzy engine: "
         f"{'rapidfuzz' if HAVE_RF else 'difflib'}"]
    L.append("\nMatch method (institutions, awards):")
    L.append(df.groupby("match_method").agg(inst=("inst_key_c", "size"),
                                            awards=("n_awards", "sum")).to_string())
    w = df["n_awards"].sum()
    L.append(f"\nShare of awards at matched institutions: {df.loc[df.unitid.notna(), 'n_awards'].sum() / w:.3f}")
    L.append("\nTier (institutions, awards, share of awards):")
    t = df.groupby("tier").agg(inst=("inst_key_c", "size"), awards=("n_awards", "sum"))
    t["share"] = (t["awards"] / w).round(3)
    L.append(t.to_string())
    L.append("\nMSI / EPSCoR (institutions, awards):")
    for c in ["msi_any", "hbcu", "tribal", "hsi", "pbi", "aanapisi", "nasnti", "epscor"]:
        L.append(f"  {c:9s}: {int(df[c].sum()):5d} inst, {int(df.loc[df[c], 'n_awards'].sum()):6d} awards")
    L.append(f"\nUnmatched but academic by name (academic_unresolved): {int(df.academic_unresolved.sum())} inst, "
             f"{int(df.loc[df.academic_unresolved, 'n_awards'].sum())} awards")
    L.append(df[df.academic_unresolved].nlargest(15, "n_awards")[["name", "state", "n_awards"]].to_string(index=False))
    L.append(f"Ambiguous matches (base/fuzzy/unresolved): {int(df.match_ambiguous.sum())} inst, "
             f"{int(df.loc[df.match_ambiguous, 'n_awards'].sum())} awards")
    L.append("\nLargest UNMATCHED institutions (check for missed universities):")
    L.append(df[df.unitid.isna() & ~df.academic_unresolved].nlargest(40, "n_awards")[["name", "state", "n_awards"]]
             .to_string(index=False))
    L.append("\nLowest-score fuzzy matches kept (check):")
    L.append(df[df.match_method == "fuzzy"].nsmallest(25, "match_score")
             [["name", "ipeds_name", "state", "match_score", "n_awards"]].to_string(index=False))
    L.append("\nLargest R1 institutions (sanity):")
    L.append(df[df.tier == "R1"].nlargest(10, "n_awards")[["name", "ipeds_name", "n_awards"]]
             .to_string(index=False))
    txt = "\n".join(L)
    with open("step4_summary.txt", "w") as f:
        f.write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
