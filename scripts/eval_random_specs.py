"""Stress test: random, fully specific sentences (exact counts of coins / enemies / cannons in exact places between numbered pipes), judged independently.

Explain-me:
  What: draws random specs  (n pipes; 2-4 placements 'N <object> before the first pipe / between the Ath and Bth pipe / after the last pipe'),
        writes each in a random wording (words or digits, '1st', 'pipe 2 and pipe 3', 'in front of' ...), sends it through the app path
        (LevelService.run, auto-widen, 'Only what I describe' on) and reads the PLAYER-VISIBLE grid with a judge that does not use the parser:
        pipe count, and for every object kind its exact slot vector [before pipe 1, between 1-2, ..., after the last pipe].  Object kinds
        that were not asked for must be absent.  The level is right only if every vector is exactly what was written.
  In/Out: -> reports/exact_count_eval/<label>/rows.jsonl (resumable) and RANDOM.md.   Try: python scripts/eval_random_specs.py --label try --n 12
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))
from text2mario.utils.env import bootstrap_env  # noqa: E402

bootstrap_env()
from eval_positions import object_slots, pipe_lefts, wilson  # noqa: E402
from test_multi_place_fuzz import OBJ, noun, place_words  # noqa: E402

from text2mario.app.service import LevelService  # noqa: E402


def make_spec(rng, max_pipes):
    n = rng.randint(2, max_pipes)
    used, spec = set(), []
    for _ in range(rng.randint(2, 4)):
        for _try in range(20):
            o, slot = rng.choice(list(OBJ)), rng.randint(0, n)
            if (o, slot) not in used:
                used.add((o, slot))
                spec.append((o, slot, rng.randint(1, 3)))
                break
    return n, spec


def sentence(rng, n, spec):
    parts = [f"{c} {noun(o, c)} {place_words(rng, s, n)}" for o, s, c in spec]
    rng.shuffle(parts)
    totals = {}
    for o, s, c in spec:
        totals[o] = totals.get(o, 0) + c
    head = f"{n} pipes, " + ", ".join(f"{t} {noun(o, t)}" for o, t in totals.items())
    return head + ", " + ", ".join(parts[:-1]) + (" and " if len(parts) > 1 else "") + parts[-1]


def judge(g, n, spec):
    pl = pipe_lefts(g)
    want = {o: [0] * (n + 1) for o in OBJ}
    for o, s, c in spec:
        want[o][s] += c
    got = {o: object_slots(g, o, pl) for o in OBJ}
    checks = {"pipes": len(pl) == n, **{o: got[o] == want[o] for o in OBJ}}
    return {"ok": all(checks.values()), "checks": checks, "got": got, "want": want, "pipes": len(pl)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="random")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--seed", type=int, default=20261130)
    ap.add_argument("--max-pipes", type=int, default=6)
    a = ap.parse_args()
    out = ROOT / "reports" / "exact_count_eval" / a.label
    out.mkdir(parents=True, exist_ok=True)
    f = out / "rows.jsonl"
    done = {json.loads(l)["i"] for l in f.open()} if f.exists() else set()
    svc = LevelService()
    rng = random.Random(a.seed)
    for i in range(a.n):
        n, spec = make_spec(rng, a.max_pipes)
        text = sentence(rng, n, spec)
        if i in done:
            continue
        row = {"i": i, "text": text, "n": n, "spec": spec}
        t0 = time.time()
        try:
            w, _ = svc.fit_width(text, 48)
            res = svc.run(text, seed=a.seed + i, w=7.5, width=w, fast=True, verify=True, auto_widen=True, only_described=True)
            lv = res.level
            from text2mario.generate.framing import LEAD
            shown = np.array(lv["display_grid"], dtype=np.uint8)[:, LEAD:LEAD + w]
            row.update({"width": w, "app_says": lv["verification"]["adherence"]["status"], **judge(shown, n, spec), "seconds": round(time.time() - t0, 1)})
            row["ok_player"] = row.pop("ok")
        except ValueError as e:
            row.update({"refused": str(e)[:200], "ok_player": False})
        with f.open("a") as fh:
            fh.write(json.dumps(row) + "\n")
        print(i, row.get("ok_player"), row.get("app_says"), row.get("width"), flush=True)
    rows = [json.loads(l) for l in f.open()]
    judged = [r for r in rows if "refused" not in r]
    ok = sum(r["ok_player"] for r in judged)
    lo, hi = wilson(ok, len(judged))
    met = [r for r in judged if r["app_says"] == "met"]
    lines = [f"# Random exact-specification stress ({a.label})", "",
             f"sentences {len(rows)}; refused with a sentence {len(rows) - len(judged)}; judged {len(judged)}; **exact on the player-visible level: {ok}/{len(judged)}** (95% CI {lo}-{hi})",
             f"app said met: {len(met)}; of those, judge disagrees: {sum(not r['ok_player'] for r in met)}", "", "## Misses", ""]
    for r in judged:
        if not r["ok_player"]:
            lines.append(f"- `{r['text']}` width {r['width']} app={r['app_says']} failed={[k for k, v in r['checks'].items() if not v]}")
    (out / "RANDOM.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
