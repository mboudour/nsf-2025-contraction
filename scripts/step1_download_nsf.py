#!/usr/bin/env python3
"""Step 1 of 8 (revision). Harvest all NSF awards with award dates in
FY2011-FY2026 through the NSF Award Search API (v1), month by month.

Revision: pagination starts at offset 0 (the first version started at 1 and
could skip the first record of every month). Records are deduplicated by id,
so this is safe whether the API counts from 0 or 1. Where the API reports a
totalCount, it is checked against the number of unique ids per month.
Output goes to a new folder (data/raw/api_v2) so the first harvest is kept
for comparison.

(The NSF bulk-download zips are currently unavailable: NSF's own S3 links
return AccessDenied.)

The API's default response already carries every field we need, including
directorate/division (dirAbbr, divAbbr, orgLongName, orgLongName2),
program element/reference codes, amounts, awardee, UEI and abstract.

Resumable: each finished month is written once to
  data/raw/api_v2/FY<year>/<yyyy>-<mm>.jsonl.gz
and skipped on rerun.

Output:
  data/raw/api_v2/FY<year>/<yyyy>-<mm>.jsonl.gz   (one JSON award per line)
  data/raw/api_v2/month_audit.csv  (month, unique ids, API totalCount)
  step1_summary.csv  (fiscal_year, n_awards, n_collaborative_titles,
                      obligated_usd, months_done)
  step1_missing_vs_first_harvest.csv  (awards found now but absent from
                      the first harvest, FY2011-2025)
"""
import csv
import gzip
import json
import os
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

FIRST_FY, LAST_FY = 2011, 2026
API = "https://api.nsf.gov/services/v1/awards.json?"
OUT = os.path.join("data", "raw", "api_v2")
OLD = os.path.join("data", "raw", "api")
WORKERS = 4
UA = {"User-Agent": "Mozilla/5.0 (research harvest; Moses.Boudourides@northwestern.edu)"}


def months_of_fy(fy):
    """FY runs Oct (fy-1) .. Sep (fy)."""
    for i in range(12):
        m = (10 + i - 1) % 12 + 1
        y = fy - 1 if m >= 10 else fy
        yield y, m


def month_range(y, m):
    start = f"{m:02d}/01/{y}"
    ny, nm = (y + 1, 1) if m == 12 else (y, m + 1)
    # last day: day before first of next month
    import datetime as dt
    last = dt.date(ny, nm, 1) - dt.timedelta(days=1)
    return start, last.strftime("%m/%d/%Y")


def call(params, tries=6):
    url = API + urllib.parse.urlencode(params)
    for k in range(1, tries + 1):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=120) as r:
                resp = json.load(r)["response"]
            if resp.get("serviceNotification"):
                raise RuntimeError(resp["serviceNotification"])
            total = (resp.get("metadata") or {}).get("totalCount")
            return resp.get("award", []), total
        except Exception as e:
            if k == tries:
                raise
            time.sleep(5 * k)


def harvest_month(fy, y, m):
    path = os.path.join(OUT, f"FY{fy}", f"{y}-{m:02d}.jsonl.gz")
    if os.path.exists(path):
        return fy, y, m, None
    start, end = month_range(y, m)
    seen, recs, off, total = set(), [], 0, None
    while True:
        page, t = call({"dateStart": start, "dateEnd": end, "rpp": 25, "offset": off})
        if t is not None:
            total = int(t)
        for a in page:
            if a.get("id") not in seen:
                seen.add(a.get("id"))
                recs.append(a)
        if len(page) < 25:
            break
        off += 25
        time.sleep(0.15)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".part"
    with gzip.open(tmp, "wt", encoding="utf-8") as f:
        for a in recs:
            f.write(json.dumps(a, ensure_ascii=False) + "\n")
    os.replace(tmp, path)
    with open(os.path.join(OUT, "month_audit.csv"), "a") as f:
        f.write(f"{y}-{m:02d},{len(recs)},{'' if total is None else total}\n")
    return fy, y, m, len(recs)


def summarize():
    rows = []
    for fy in range(FIRST_FY, LAST_FY + 1):
        d = os.path.join(OUT, f"FY{fy}")
        ids, collab, amt, months = set(), 0, 0.0, 0
        for y, m in months_of_fy(fy):
            p = os.path.join(d, f"{y}-{m:02d}.jsonl.gz")
            if not os.path.exists(p):
                continue
            months += 1
            with gzip.open(p, "rt", encoding="utf-8") as f:
                for line in f:
                    a = json.loads(line)
                    if a["id"] in ids:
                        continue
                    ids.add(a["id"])
                    if str(a.get("title", "")).lower().startswith("collaborative research"):
                        collab += 1
                    try:
                        amt += float(a.get("fundsObligatedAmt") or 0)
                    except ValueError:
                        pass
        rows.append([fy, len(ids), collab, round(amt), months])
    with open("step1_summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["fiscal_year", "n_awards", "n_collaborative_titles",
                    "obligated_usd", "months_done"])
        w.writerows(rows)
    return rows


def compare_with_first_harvest():
    """Awards present now but absent from the first harvest (FY2011-2025)."""
    def ids_in(root, fy_max):
        out = {}
        for fy in range(FIRST_FY, fy_max + 1):
            for y, m in months_of_fy(fy):
                p = os.path.join(root, f"FY{fy}", f"{y}-{m:02d}.jsonl.gz")
                if not os.path.exists(p):
                    continue
                with gzip.open(p, "rt", encoding="utf-8") as f:
                    for line in f:
                        a = json.loads(line)
                        out[a["id"]] = (fy, a.get("awardeeName", ""), a.get("title", ""))
        return out
    if not os.path.isdir(OLD):
        print("First harvest folder not found; comparison skipped.")
        return
    old, new = ids_in(OLD, 2025), ids_in(OUT, 2025)
    miss = {k: v for k, v in new.items() if k not in old}
    with open("step1_missing_vs_first_harvest.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "fiscal_year", "awardee", "title"])
        for k, v in sorted(miss.items()):
            w.writerow([k, *v])
    print(f"\nAwards FY2011-2025: first harvest {len(old)}, now {len(new)}, "
          f"newly found {len(miss)}, dropped {len(set(old) - set(new))}")


def main():
    jobs = [(fy, y, m) for fy in range(FIRST_FY, LAST_FY + 1) for y, m in months_of_fy(fy)]
    failed = []
    t0 = time.time()
    with ThreadPoolExecutor(WORKERS) as ex:
        futs = {ex.submit(harvest_month, *j): j for j in jobs}
        for i, fut in enumerate(as_completed(futs), 1):
            fy, y, m = futs[fut]
            try:
                _, _, _, n = fut.result()
                msg = "cached" if n is None else f"{n} awards"
            except Exception as e:
                failed.append((fy, y, m))
                msg = f"FAILED ({e})"
            print(f"[{i}/{len(jobs)}] FY{fy} {y}-{m:02d}: {msg}  "
                  f"({(time.time() - t0) / 60:.1f} min)", flush=True)
    rows = summarize()
    print("\nfiscal_year, n_awards, n_collaborative_titles, obligated_usd, months_done")
    for r in rows:
        print(*r, sep=", ")
    compare_with_first_harvest()
    audit = os.path.join(OUT, "month_audit.csv")
    if os.path.exists(audit):
        bad = []
        with open(audit) as f:
            for line in f:
                ym, n, t = line.strip().split(",")
                if t and int(t) != int(n):
                    bad.append((ym, n, t))
        print(f"Months where unique ids differ from API totalCount: {len(bad)}", bad[:20])
    if failed:
        print("\nFAILED months (rerun the script to retry):", failed)
        sys.exit(1)


if __name__ == "__main__":
    main()
