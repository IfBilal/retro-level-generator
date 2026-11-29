"""End-to-end CFG sweep: does a lower guidance scale w keep count/position accuracy AND give cleaner, faster levels?

Explain-me:
  What: runs a fixed set of sentences (counts and positions) through the full app pipeline at several w, same seeds, and records per level:
        exact (independent judge of scripts/eval_positions.py), seconds, the adherence extra draws, broken-structure counts from the sanitizer,
        pipe fragments / stacked lips found by my own counter, and 'route found'.
  In/Out: -> reports/exact_count_eval/<label>/wsweep_rows.jsonl (resumable) and WSWEEP.md.
  Why: the RCA (scripts/rca_model.py) showed the model over-draws objects more as w grows; w=7.5 was frozen for concept presence, which ignores counts.
"""
import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from text2mario.utils.env import bootstrap_env  # noqa: E402

bootstrap_env()
from eval_exact_counts import ascii_grid, pipe_runs  # noqa: E402
from eval_positions import CASES, judge  # noqa: E402

from text2mario.app.service import LevelService  # noqa: E402
from text2mario.data import tiles as T  # noqa: E402

LEAD = 3
USE = ["c_5p_4e", "c_4p_3e", "p_user_original", "p_5p_4e_2_2", "o_first_before_second_after", "p_all_after", "e_one_before_each"]


def defects(g: np.ndarray) -> dict:
    lips = int(((g[:, :-1] == T.PIPE_TL) & (g[:, 1:] == T.PIPE_TR)).sum())
    halves = int((g == T.PIPE_TL).sum()) + int((g == T.PIPE_TR).sum()) - 2 * lips
    return {"stacked_lips": max(lips - len(pipe_runs(g)), 0), "orphan_halves": max(halves, 0)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="wsweep")
    ap.add_argument("--ws", default="2,3,5,7.5")
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--width", type=int, default=80)
    ap.add_argument("--clean", choices=["on", "off"], default=None, help="override adherence.prefer_clean_windows for an A/B comparison")
    a = ap.parse_args()
    if a.clean:
        from text2mario.generate import adherence
        adherence._A["prefer_clean_windows"] = a.clean == "on"
    out = ROOT / "reports" / "exact_count_eval" / a.label
    out.mkdir(parents=True, exist_ok=True)
    rp = out / "wsweep_rows.jsonl"
    done = {(r["case"], r["w"], r["seed"]) for r in map(json.loads, rp.read_text().splitlines())} if rp.exists() else set()
    svc = LevelService()
    t0 = time.time()
    with open(rp, "a", encoding="utf-8") as f:
        for w in [float(x) for x in a.ws.split(",")]:
            for name in USE:
                case = CASES[name]
                for i in range(a.seeds):
                    seed = 9_800_000 + 100 * (sum(map(ord, name)) % 50) + i               # the same seeds for every w
                    if (name, w, seed) in done:
                        continue
                    t1 = time.time()
                    try:
                        res = svc.run(case["text"], seed=seed, w=w, width=a.width, fast=True, verify=True)
                    except ValueError as e:
                        row = {"case": name, "w": w, "seed": seed, "refused": str(e)[:200]}
                    else:
                        g = np.array(res.level["raw_grid"], dtype=np.uint8)[:, LEAD:LEAD + a.width]
                        gd = np.array(res.level["display_grid"], dtype=np.uint8)[:, LEAD:LEAD + a.width]
                        v = res.level["verification"]
                        j, jr = judge(gd, case), judge(g, case)
                        row = {"case": name, "w": w, "seed": seed, "ok": j["all"], "ok_raw": jr["all"], "app_says": v["adherence"]["status"], "seconds": round(time.time() - t1, 2),
                               "extra_draws": v["adherence"]["extra_draws"], "redraws": v["adherence"]["window_redraws"], "route": v["status"],
                               "broken_pipes": res.level["sanitizer"]["broken_pipes"], **defects(g), "grid": ascii_grid(g), "display": ascii_grid(gd)}
                    f.write(json.dumps(row) + "\n")
                    f.flush()
            print(f"[{time.time() - t0:5.0f}s] w={w} done", flush=True)
    rows = [json.loads(x) for x in rp.read_text().splitlines()]
    by = defaultdict(list)
    for r in rows:
        if "refused" not in r:
            by[r["w"]].append(r)
    L = [f"# CFG sweep, full pipeline, width {a.width}, fast mode, {len(USE)} sentences x {a.seeds} seeds per w", "",
         "| w | levels | exact (player's view) | app says met | median s | mean extra draws | route found | levels with a pipe fragment | levels with stacked lips | mean sanitizer broken pipes |", "|---|---|---|---|---|---|---|---|---|---|"]
    for w, rs in sorted(by.items()):
        L.append(f"| {w} | {len(rs)} | {sum(r['ok'] for r in rs)}/{len(rs)} | {sum(r['app_says'] == 'met' for r in rs)}/{len(rs)} | {np.median([r['seconds'] for r in rs]):.1f} | "
                 f"{np.mean([r['extra_draws'] for r in rs]):.1f} | {sum(r['route'] == 'verified' for r in rs)}/{len(rs)} | {sum(r['orphan_halves'] > 0 for r in rs)}/{len(rs)} | "
                 f"{sum(r['stacked_lips'] > 0 for r in rs)}/{len(rs)} | {np.mean([r['broken_pipes'] for r in rs]):.2f} |")
    (out / "WSWEEP.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
