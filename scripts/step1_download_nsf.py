#!/usr/bin/env python3
"""Step 1 of 8. Harvest all NSF awards with award dates in FY2011-FY2025
through the NSF Award Search API (v1), month by month.

(The NSF bulk-download zips are currently unavailable: NSF's own S3 links
return AccessDenied.)

The API's default response already carries every field we need, including
directorate/division (dirAbbr, divAbbr, orgLongName, orgLongName2),
program element/reference codes, amounts, awardee, UEI and abstract.

Resumable: each finished month is written once to
  data/raw/api/FY<year>/<yyyy>-<mm>.jsonl.gz
and skipped on rerun.

Output:
  data/raw/api/FY<year>/<yyyy>-<mm>.jsonl.gz   (one JSON award per line)
  step1_summary.csv  (fiscal_year, n_awards, n_collaborative_titles,
                      obligated_usd, months_done)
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

FIRST_FY, LAST_FY = 2011, 2025
API = "https://api.nsf.gov/services/v1/awards.json?"
OUT = os.path.join("data", "raw", "api")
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
            return resp.get("award", [])
        except Exception as e:
            if k == tries:
                raise
            time.sleep(5 * k)


def harvest_month(fy, y, m):
    path = os.path.join(OUT, f"FY{fy}", f"{y}-{m:02d}.jsonl.gz")
    if os.path.exists(path):
        return fy, y, m, None
    start, end = month_range(y, m)
    seen, recs, off = set(), [], 1
    while True:
        page = call({"dateStart": start, "dateEnd": end, "rpp": 25, "offset": off})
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
    if failed:
        print("\nFAILED months (rerun the script to retry):", failed)
        sys.exit(1)


if __name__ == "__main__":
    main()
