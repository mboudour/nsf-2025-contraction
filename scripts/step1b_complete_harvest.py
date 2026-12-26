#!/usr/bin/env python3
"""Step 1b. Complete the NSF award harvest, FY2011-FY2026.

Why: the API pages its results in an unstable order, so paging through a
month both repeats and skips awards. The two monthly harvests overlap only
partly, and both fall short of the API's own totalCount.

How: every award already downloaded (data/raw/api and data/raw/api_v2) is
used as a seed. Then each single day is queried. Its pages are re-read,
pass after pass, until the unique ids for that day reach the API's
totalCount, or MAX_PASSES is used up. Days that the seeds already cover
completely cost one call.

Output:
  data/raw/api_v3/FY<year>/<yyyy>-<mm>.jsonl.gz  (complete months)
  data/raw/api_v3/day_audit.csv   (day, unique ids, totalCount, passes)
  step1_summary.csv                (rewritten for api_v3)
  step1b_gaps.csv                  (days still short of totalCount)
Resumable: finished days are listed in day_audit.csv and skipped on rerun.
"""
import csv
import datetime as dt
import gzip
import json
import os
import sys
import threading
import time
import urllib.parse
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

FIRST_FY, LAST_FY = 2011, 2026
API = "https://api.nsf.gov/services/v1/awards.json?"
SEEDS = [os.path.join("data", "raw", "api"), os.path.join("data", "raw", "api_v2")]
OUT = os.path.join("data", "raw", "api_v3")
AUDIT = os.path.join(OUT, "day_audit.csv")
WORKERS = 6
MAX_PASSES = 12
UA = {"User-Agent": "Mozilla/5.0 (research harvest; Moses.Boudourides@northwestern.edu)"}
lock = threading.Lock()


def fy_of(d):
    return d.year + 1 if d.month >= 10 else d.year


def parse_date(s):
    try:
        return dt.datetime.strptime(s, "%m/%d/%Y").date()
    except (TypeError, ValueError):
        return None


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
            return resp.get("award", []), (None if total is None else int(total))
        except Exception:
            if k == tries:
                raise
            time.sleep(5 * k)


def load_seeds():
    """id -> record, grouped by award date."""
    by_day = defaultdict(dict)
    n = 0
    for root in SEEDS:
        if not os.path.isdir(root):
            continue
        for dirpath, _, files in os.walk(root):
            for fn in files:
                if not fn.endswith(".jsonl.gz"):
                    continue
                with gzip.open(os.path.join(dirpath, fn), "rt", encoding="utf-8") as f:
                    for line in f:
                        a = json.loads(line)
                        d = parse_date(a.get("date"))
                        if d is not None:
                            by_day[d][a["id"]] = a
                            n += 1
    return by_day, n


def harvest_day(d, seed):
    s = d.strftime("%m/%d/%Y")
    recs = dict(seed)
    page, total = call({"dateStart": s, "dateEnd": s, "rpp": 25, "offset": 0})
    for a in page:
        recs.setdefault(a["id"], a)
    passes = 0
    while total is not None and len(recs) < total and passes < MAX_PASSES:
        passes += 1
        off = 25 if passes == 1 else 0
        while off < total + 25:
            pg, t = call({"dateStart": s, "dateEnd": s, "rpp": 25, "offset": off})
            for a in pg:
                recs.setdefault(a["id"], a)
            if len(pg) < 25:
                break
            off += 25
            time.sleep(0.1)
    # keep only records whose award date is this day
    recs = {k: v for k, v in recs.items() if parse_date(v.get("date")) == d}
    return d, recs, total, passes


def main():
    os.makedirs(OUT, exist_ok=True)
    print("Loading earlier harvests as seeds ...", flush=True)
    seeds, n_seed = load_seeds()
    print(f"  {n_seed} seed records on {len(seeds)} days", flush=True)

    done = {}
    if os.path.exists(AUDIT):
        with open(AUDIT) as f:
            for r in csv.reader(f):
                done[r[0]] = r
    store_dir = os.path.join(OUT, "days")
    os.makedirs(store_dir, exist_ok=True)

    first = dt.date(FIRST_FY - 1, 10, 1)
    last = dt.date(LAST_FY, 9, 30)
    days = [first + dt.timedelta(i) for i in range((last - first).days + 1)]
    todo = [d for d in days if d.isoformat() not in done]
    print(f"Days: {len(days)}, already done: {len(days) - len(todo)}", flush=True)

    t0 = time.time()
    failed = []
    with ThreadPoolExecutor(WORKERS) as ex:
        futs = {ex.submit(harvest_day, d, seeds.get(d, {})): d for d in todo}
        for i, fut in enumerate(as_completed(futs), 1):
            d = futs[fut]
            try:
                _, recs, total, passes = fut.result()
            except Exception as e:
                failed.append(d)
                print(f"[{i}/{len(todo)}] {d} FAILED ({e})", flush=True)
                continue
            p = os.path.join(store_dir, f"{d.isoformat()}.jsonl.gz")
            with gzip.open(p + ".part", "wt", encoding="utf-8") as f:
                for a in recs.values():
                    f.write(json.dumps(a, ensure_ascii=False) + "\n")
            os.replace(p + ".part", p)
            with lock, open(AUDIT, "a", newline="") as f:
                csv.writer(f).writerow([d.isoformat(), len(recs),
                                        "" if total is None else total, passes])
            if i % 50 == 0 or i == len(todo):
                print(f"[{i}/{len(todo)}] {d}: {len(recs)}/{total} "
                      f"({(time.time() - t0) / 60:.1f} min)", flush=True)

    # assemble months
    by_month = defaultdict(dict)
    for fn in sorted(os.listdir(store_dir)):
        if not fn.endswith(".jsonl.gz"):
            continue
        d = dt.date.fromisoformat(fn[:10])
        with gzip.open(os.path.join(store_dir, fn), "rt", encoding="utf-8") as f:
            for line in f:
                a = json.loads(line)
                by_month[(fy_of(d), d.year, d.month)][a["id"]] = a
    for (fy, y, m), recs in by_month.items():
        p = os.path.join(OUT, f"FY{fy}", f"{y}-{m:02d}.jsonl.gz")
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with gzip.open(p, "wt", encoding="utf-8") as f:
            for a in recs.values():
                f.write(json.dumps(a, ensure_ascii=False) + "\n")

    # summary and gaps
    audit = list(csv.reader(open(AUDIT)))
    gaps = [r for r in audit if r[2] and int(r[1]) < int(r[2])]
    with open("step1b_gaps.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["day", "unique_ids", "totalCount", "passes"])
        w.writerows(sorted(gaps))
    tot_by_fy = defaultdict(lambda: [0, 0])
    for r in audit:
        fy = fy_of(dt.date.fromisoformat(r[0]))
        tot_by_fy[fy][0] += int(r[1])
        tot_by_fy[fy][1] += int(r[2]) if r[2] else int(r[1])
    rows = []
    for fy in range(FIRST_FY, LAST_FY + 1):
        ids, collab, amt = set(), 0, 0.0
        for y, m in [((fy - 1) if mm >= 10 else fy, mm) for mm in list(range(10, 13)) + list(range(1, 10))]:
            p = os.path.join(OUT, f"FY{fy}", f"{y}-{m:02d}.jsonl.gz")
            if not os.path.exists(p):
                continue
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
        rows.append([fy, len(ids), tot_by_fy[fy][1], collab, round(amt)])
    with open("step1_summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["fiscal_year", "n_awards", "api_totalCount", "n_collaborative_titles",
                    "obligated_usd"])
        w.writerows(rows)
    print("\nfiscal_year, n_awards, api_totalCount, n_collaborative_titles, obligated_usd")
    for r in rows:
        print(*r, sep=", ")
    print(f"\nDays still short of totalCount: {len(gaps)} "
          f"(missing awards: {sum(int(r[2]) - int(r[1]) for r in gaps)})")
    if failed:
        print("FAILED days (rerun the script to retry):", len(failed))
        sys.exit(1)


if __name__ == "__main__":
    main()
