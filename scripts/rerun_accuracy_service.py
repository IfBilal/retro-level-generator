"""Re-run every sentence of the web accuracy report through the app's service layer on the CURRENT code: python scripts/rerun_accuracy_service.py

Explain-me:
  What: reports/accuracy_report/results.csv lists the 198 sentences that were typed into the real web page on 30 Nov.  The parser and the planner changed later,
        so this script feeds the same sentences to the same service call the page uses (seed 1234, w 7.5, fast mode, auto-widen, "Only what I describe" on) and
        records whether the counts were met on the raw level, refused with a message, or unmet.  It does NOT drive the browser page: it checks that the code
        behind the page still gives the answers the page report shows.
  In/Out: reports/accuracy_report/results.csv -> reports/accuracy_report/rerun_service.json (+ a one-line summary on screen).  Previous: build_accuracy_report.py.
  Try: python scripts/rerun_accuracy_service.py --limit 5
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    from text2mario.utils.env import bootstrap_env
    bootstrap_env()
    from text2mario.app.service import LevelService
    svc = LevelService()
    rows = list(csv.DictReader(open(ROOT / "reports/accuracy_report/results.csv")))
    rows = rows[:a.limit] if a.limit else rows
    out = []
    for r in rows:
        t0 = time.time()
        try:
            res = svc.run(r["prompt"], seed=1234, w=7.5, width=48, fast=True, verify=True, auto_widen=True, only_described=True)
            status = res.level["verification"]["adherence"]["status"]
            unmet = [f"{c['topic']} want {c['lo']}-{c['hi']} got {c['got']}" for c in res.level["verification"]["adherence"]["constraints"] if not c["met"]]
        except ValueError as e:
            status, unmet = "refused", [str(e)[:160]]
        out.append({"id": r["id"], "group": r["group"], "prompt": r["prompt"], "web_report_result": r["result"], "status_now": status, "unmet": unmet, "seconds": round(time.time() - t0, 1)})
        print(r["id"], status, flush=True)
    summ = {k: sum(1 for o in out if o["status_now"] == k) for k in ("met", "unmet", "refused")}
    (ROOT / "reports/accuracy_report/rerun_service.json").write_text(json.dumps({"summary": summ, "n": len(out), "rows": out}, indent=1))
    print("SUMMARY", summ, len(out))


if __name__ == "__main__":
    main()
