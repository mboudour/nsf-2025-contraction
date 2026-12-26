#!/usr/bin/env python3
"""Step 5 of 8. Classify award topics in code.

1. Priority-sensitive keyword flags on title + abstract (NSF's boilerplate
   closing sentence removed first):
     dei           >= 2 distinct DEI / broadening-participation terms
                   (scientific uses such as "genetic diversity", "fluid
                   inclusion", "minority carrier" are removed before matching)
     misinfo       misinformation / disinformation / content moderation ...
     env_justice   environmental / climate / energy justice ...
     climate       climate change / decarbonization ... (reported separately)
     priority_sensitive = dei | misinfo | env_justice
2. NSF's 2025 terminated-awards list (official CSV) -> `terminated` flag.
   Validation: termination rate of flagged vs unflagged awards that were
   active in 2025 (awarded FY2021-FY2024), with odds ratio and Fisher test.
3. Topic model: NMF (K topics) on TF-IDF of title + abstract. Revision:
   vocabulary and topics are fitted on awards made before FY2025 only, then
   applied to every award, so topics do not depend on the contraction years.
   DEI terms are counted as distinct concepts (e.g. "hispanic" and
   "hispanic-serving" count once). Validation uses awards actually active
   when the terminations were made (start <= May 2025, end >= April 2025).

Input : data/processed/awards_analysis.parquet   (Step 3)
Output: data/processed/award_topics.parquet       id + flags + terminated + topic
        data/processed/topics.csv                 topic, top terms, n awards
        step5_summary.txt                         diagnostics to upload
"""
import io
import os
import re
import urllib.request

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import TfidfVectorizer

PROC = os.path.join("data", "processed")
EXT = os.path.join("data", "external")
TERM_URL = "https://nsf-gov-resources.nsf.gov/files/NSF-Terminated-Awards.csv"
UA = {"User-Agent": "Mozilla/5.0 (research; Moses.Boudourides@northwestern.edu)"}
K = 40

BOILER = re.compile(r"this award reflects nsf'?s statutory mission.*?(criteria|$)\.?", re.I | re.S)
NEUTRALIZE = re.compile(
    r"\b(genetic|species|functional|phylogenetic|microbial|taxonomic|chemical|structural|"
    r"molecular|morphological|ecological|biological|genomic|allelic|isotopic|spectral|"
    r"plant|animal|fungal|bacterial|viral|community|habitat|landscape|trait)\s+diversity\b"
    r"|\b(fluid|melt|mineral|crystal|solid|gas|oxide|inclusion\s+body)\s+inclusions?\b"
    r"|\bminority\s+(carrier|carriers|spin|phase|species|component)\b"
    r"|\bequity\s+(market|markets|premium|returns?)\b", re.I)
DEI_TERMS = [
    r"diversity", r"equity", r"equitable", r"inclusion", r"inclusive", r"inclusivity",
    r"under-?represented", r"underserved", r"marginali[sz]ed", r"minorit(?:y|ies)",
    r"historically excluded", r"broad(?:en|ening) participation", r"bipoc", r"hispanic",
    r"latin[oax]s?", r"african[- ]americans?", r"women in (?:stem|science|engineering|computing)",
    r"gender", r"lgbt\w*", r"racial", r"racism", r"anti-?racis\w*", r"social justice",
    r"indigenous", r"tribal", r"first[- ]generation", r"intersectional\w*", r"hbcus?",
    r"minority[- ]serving", r"hispanic[- ]serving",
]
CONCEPTS = [
    [r"diversity"], [r"equity", r"equitable"], [r"inclusion", r"inclusive", r"inclusivity"],
    [r"under-?represented", r"underserved", r"marginali[sz]ed", r"historically excluded"],
    [r"minorit(?:y|ies)", r"minority[- ]serving"], [r"broad(?:en|ening) participation"],
    [r"bipoc", r"racial", r"racism", r"anti-?racis\w*"],
    [r"hispanic", r"hispanic[- ]serving", r"latin[oax]s?"], [r"african[- ]americans?", r"hbcus?"],
    [r"women in (?:stem|science|engineering|computing)", r"gender"], [r"lgbt\w*"],
    [r"social justice"], [r"indigenous", r"tribal"], [r"first[- ]generation"], [r"intersectional\w*"],
]
DEI_RE = [re.compile(r"\b(?:" + "|".join(g) + r")\b", re.I) for g in CONCEPTS]
MISINFO_RE = re.compile(r"\b(misinformation|disinformation|malinformation|mis/disinformation|"
                        r"fact[- ]check\w*|content moderation|fake news|information integrity)\b", re.I)
EJ_RE = re.compile(r"\b(environmental justice|climate justice|energy justice|"
                   r"frontline communit\w*|justice40)\b", re.I)
CLIMATE_RE = re.compile(r"\b(climate change|global warming|decarboni[sz]\w*|greenhouse gas\w*|"
                        r"carbon emissions?|net[- ]zero)\b", re.I)


def read(name):
    p = os.path.join(PROC, name + ".parquet")
    if os.path.exists(p):
        return pd.read_parquet(p)
    return pd.read_csv(os.path.join(PROC, name + ".csv.gz"), dtype={"id": str})


def terminations():
    os.makedirs(EXT, exist_ok=True)
    p = os.path.join(EXT, "NSF-Terminated-Awards.csv")
    if not os.path.exists(p):
        req = urllib.request.Request(TERM_URL, headers=UA)
        with urllib.request.urlopen(req, timeout=120) as r, open(p, "wb") as f:
            f.write(r.read())
    t = pd.read_csv(p, dtype=str, encoding="latin-1")
    best, col = 0, None
    for c in t.columns:
        share = t[c].astype(str).str.strip().str.fullmatch(r"\d{6,7}").mean()
        if share > best:
            best, col = share, c
    ids = set(t[col].astype(str).str.strip().str.zfill(7))
    return ids, col, len(t), list(t.columns)


def flags(text):
    t = BOILER.sub(" ", text)
    t = NEUTRALIZE.sub(" ", t)
    n_dei = sum(1 for r in DEI_RE if r.search(t))
    return n_dei, bool(MISINFO_RE.search(t)), bool(EJ_RE.search(t)), bool(CLIMATE_RE.search(t))


def main():
    a = read("awards_analysis")
    a["id"] = a["id"].astype(str).str.zfill(7)
    text = (a["title"].fillna("") + ". " + a["abstractText"].fillna("")).tolist()

    f = pd.DataFrame([flags(x) for x in text], columns=["n_dei_terms", "misinfo", "env_justice", "climate"])
    f.index = a.index
    a = a.join(f)
    a["dei"] = a["n_dei_terms"] >= 2
    a["priority_sensitive"] = a["dei"] | a["misinfo"] | a["env_justice"]

    ids, tcol, n_term_rows, tcols = terminations()
    a["terminated"] = a["id"].isin(ids)

    # topic model
    clean = [BOILER.sub(" ", x) for x in text]
    vec = TfidfVectorizer(stop_words="english", min_df=20, max_df=0.3, max_features=30000,
                          ngram_range=(1, 2), token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z\-]{2,}\b",
                          sublinear_tf=True, dtype=np.float32)
    pre = (a["fy"] <= 2024).to_numpy()
    clean_pre = [c for c, k in zip(clean, pre) if k]
    X_pre = vec.fit_transform(clean_pre)
    nmf = NMF(n_components=K, init="nndsvda", max_iter=400, random_state=0)
    nmf.fit(X_pre)
    X = vec.transform(clean)
    W = nmf.transform(X)
    terms = np.array(vec.get_feature_names_out())
    a["topic"] = W.argmax(axis=1)
    a["topic_w"] = W.max(axis=1) / np.maximum(W.sum(axis=1), 1e-12)
    top = [", ".join(terms[np.argsort(-row)[:12]]) for row in nmf.components_]
    tp = pd.DataFrame({"topic": range(K), "top_terms": top})
    tp["n_awards"] = tp["topic"].map(a["topic"].value_counts()).fillna(0).astype(int)
    tp["share_priority_sensitive"] = tp["topic"].map(a.groupby("topic")["priority_sensitive"].mean()).round(3)
    tp.to_csv(os.path.join(PROC, "topics.csv"), index=False)

    keep = ["id", "fy", "project_id", "inst_key_c", "dirAbbr", "n_dei_terms", "dei", "misinfo", "env_justice",
            "climate", "priority_sensitive", "terminated", "topic", "topic_w"]
    out = a[keep]
    try:
        out.to_parquet(os.path.join(PROC, "award_topics.parquet"), index=False)
        outname = "award_topics.parquet"
    except Exception:
        out.to_csv(os.path.join(PROC, "award_topics.csv.gz"), index=False, compression="gzip")
        outname = "award_topics.csv.gz"

    # diagnostics
    L = [f"awards: {len(a)}; output: {outname}; NMF K={K}, vocabulary {X.shape[1]}",
         f"termination list rows: {n_term_rows}; award-id column: {tcol!r}; columns: {tcols}",
         f"terminated awards found in analysis sample: {int(a['terminated'].sum())}"]
    L.append("\nShare flagged by FY:")
    L.append(a.groupby("fy")[["dei", "misinfo", "env_justice", "climate", "priority_sensitive"]]
             .mean().round(3).to_string())
    L.append("\nShare flagged by directorate (FY2013-2024 vs FY2025):")
    d = a.assign(period=np.where(a["fy"] == 2025, "FY2025", "FY2013-24"))
    d = d[d["fy"] >= 2013]
    L.append(d.pivot_table(index="dirAbbr", columns="period", values="priority_sensitive",
                           aggfunc="mean").round(3).to_string())
    sd = pd.to_datetime(a["startDate"]).fillna(pd.to_datetime(a["date"]))
    ed = pd.to_datetime(a["expDate"])
    act = a[(sd <= "2025-05-31") & (ed >= "2025-04-01")]
    L.append(f"\nValidation on awards active in April-May 2025 (n={len(act)}; terminated among them "
             f"{int(act['terminated'].sum())} of {int(a['terminated'].sum())}):")
    for c in ["dei", "misinfo", "env_justice", "climate", "priority_sensitive"]:
        tab = pd.crosstab(act[c], act["terminated"]).reindex(index=[False, True], columns=[False, True],
                                                             fill_value=0)
        orr, p = fisher_exact(tab.values)
        r1 = tab.loc[True, True] / max(tab.loc[True].sum(), 1)
        r0 = tab.loc[False, True] / max(tab.loc[False].sum(), 1)
        L.append(f"  {c:18s} termination rate flagged {r1:.4f} vs unflagged {r0:.4f}; "
                 f"OR {orr:.1f}; Fisher p {p:.1e}; flagged share of terminated "
                 f"{tab.loc[True, True] / max(tab[True].sum(), 1):.3f}")
    L.append("\nTerminated awards by directorate:")
    L.append(a[a["terminated"]]["dirAbbr"].value_counts().to_string())
    L.append("\nTopics (top terms, n awards, share priority-sensitive):")
    L.append(tp.to_string(index=False, max_colwidth=110))
    txt = "\n".join(L)
    with open("step5_summary.txt", "w") as fh:
        fh.write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
