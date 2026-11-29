"""Positional-prompt audit: python scripts/audit_positional.py --label NAME [--seeds 9301,9302] [--width 48] [--cases a,b]

Explain-me:
  What: runs sentences with before / after / between through the SAME path as the app (LevelService.run) and judges the RAW level with a
        counter that does not use the repo's detector: pipes by their left column, enemies by tile.  'before the first pipe' = enemies whose column
        is left of the first pipe's column; 'after the last pipe' = right of the last pipe's column; 'between' = between pipe 1 and 2.
  In/Out: -> reports/audit3/<label>/rows.jsonl + RESULTS.md (pass rate per case, 95% Wilson CI, seconds per level).
  Previous: text/positional.py (rewrite), generate/adherence.py (region check).  Next: reports/audit3/*.md.
  Try: --cases user_example --seeds 9301,9302 --width 80 (wider levels give each part more columns).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from text2mario.app.service import LevelService
from text2mario.data import tiles as T
from text2mario.eval.count_audit import wilson

CASES = {
    "user_example": dict(text="put 3 pipes and 5 enemies, 3 enemies before the first pipe and the last 2 enemies after the last pipe", pipes=3, before=3, after=2),
    "short_form": dict(text="3 pipes and 5 enemies, 3 before the first pipe and 2 after the last pipe", pipes=3, before=3, after=2),
    "one_pipe": dict(text="1 pipe, 2 enemies before the first pipe and 1 after the last pipe", pipes=1, before=2, after=1),
    "two_pipes": dict(text="2 pipes, 2 enemies before the first pipe and 2 enemies after the last pipe", pipes=2, before=2, after=2),
    "between": dict(text="two pipes, 3 enemies between them", pipes=2, between=3),
    "only_before": dict(text="2 pipes and 3 enemies before the first pipe", pipes=2, before=3, after=0),
    "only_after": dict(text="2 pipes and 2 enemies after the last pipe", pipes=2, before=0, after=2),
}


def pipe_cols(g: np.ndarray) -> list[int]:
    """Left column of every pipe (independent of the detector: one run of left-half tiles = one pipe)."""
    cols = []
    for c in range(g.shape[1]):
        run = False
        for r in range(g.shape[0]):
            left = int(g[r, c]) in (T.PIPE_TL, T.PIPE_BL)
            if left and not run:
                cols.append(c)
            run = left
    return cols


def judge(g: np.ndarray, case: dict) -> dict:
    pc = pipe_cols(g)
    ec = [int(c) for c in np.nonzero((g == T.ENEMY_ID).any(axis=0))[0] for _ in range(int((g[:, c] == T.ENEMY_ID).sum()))]
    out = {"pipes": len(pc), "pipe_cols": pc, "enemy_cols": ec}
    ok = len(pc) == case["pipes"]
    if "between" in case:
        ok = ok and len(pc) == 2 and sum(pc[0] < c < pc[1] for c in ec) == case["between"] == len(ec)
    else:
        n_before = sum(c < pc[0] for c in ec) if pc else -1
        n_after = sum(c > pc[-1] for c in ec) if pc else -1
        out |= {"before": n_before, "after": n_after}
        ok = ok and n_before == case["before"] and n_after == case["after"] and len(ec) == case["before"] + case["after"]
    out["ok"] = bool(ok)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--seeds", default="9301,9302,9303,9304,9305")
    ap.add_argument("--width", type=int, default=48)
    ap.add_argument("--cases", default=",".join(CASES))
    a = ap.parse_args()
    out = ROOT / "reports" / "audit3" / a.label
    out.mkdir(parents=True, exist_ok=True)
    svc = LevelService()
    rows = []
    with open(out / "rows.jsonl", "a") as f:
        for name in a.cases.split(","):
            for s in (int(x) for x in a.seeds.split(",")):
                t0 = time.time()
                try:
                    res = svc.run(CASES[name]["text"], seed=s, w=7.5, width=a.width, fast=True)
                except ValueError as e:
                    row = {"case": name, "seed": s, "refused": str(e)[:200], "ok": False}
                else:
                    g = np.asarray(res.level["raw_grid"])[:, 3:3 + a.width]
                    adh = res.level["verification"].get("adherence", {})
                    row = {"case": name, "seed": s, "adherence": adh.get("status"), "reason": res.level["verification"].get("reason"), **judge(g, CASES[name])}
                row["seconds"] = round(time.time() - t0, 1)
                rows.append(row)
                f.write(json.dumps(row) + "\n")
                f.flush()
                print(name, s, row.get("ok"), row.get("adherence"), row["seconds"], flush=True)
    lines = ["| case | pass | rate | 95% CI | median s |", "|---|---|---|---|---|"]
    for name in a.cases.split(","):
        r = [x for x in rows if x["case"] == name]
        k = sum(x["ok"] for x in r)
        lo, hi = wilson(k, len(r))
        lines.append(f"| {name} | {k}/{len(r)} | {k / len(r):.0%} | {lo:.0%}-{hi:.0%} | {np.median([x['seconds'] for x in r]):.0f} |")
    (out / "RESULTS.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
