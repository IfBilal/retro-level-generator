"""Position evaluation: counts AND where the enemies stand relative to the pipes, judged on the RAW generated level.

Explain-me:
  What: sends sentences such as "4 pipes and 3 enemies, 1 enemy before the first pipe and 2 enemies after the last pipe" through the same
        path as the app (LevelService.run) and reads the generated tiles with an independent judge: pipes = complete '<>' lips (left column),
        enemies = 'E' tiles.  The level becomes a left-to-right slot vector  [before pipe 1, between 1-2, ..., after the last pipe]  of enemy
        counts (an enemy standing exactly over a pipe is reported as 'over'), and each case states which slots must hold exactly what.
  Ordinals ("the FIRST enemy before the first pipe, the SECOND enemy after the last pipe") are read left to right: enemy #1 is the leftmost enemy,
        so "enemy #2 after the last pipe" also puts enemies #3, #4 after it.  A case may leave slots free (None).
  In/Out: -> reports/exact_count_eval/<label>/pos_rows.jsonl (resumable) and POSITIONS.md.
  Try: python scripts/eval_positions.py --label try --seeds 3 --width 80
"""
import argparse
import json
import math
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
from text2mario.app.service import LevelService  # noqa: E402
from text2mario.data import tiles as T  # noqa: E402

LEAD = 3
SEED_BASE = 9_300_000   # never used by an earlier audit (those used 1000-7009 and 9301-9303 for the old position runs)


def pipe_lefts(g: np.ndarray) -> list[int]:
    """Left column of every pipe (a maximal vertical run of pipe halves; shared definition with eval_exact_counts)."""
    from eval_exact_counts import pipe_runs
    return sorted(pipe_runs(g))


def slots(g: np.ndarray) -> dict:
    """{'pipes': n, 'enemies': m, 'slots': [..n+1 counts..], 'over': enemies standing in a pipe's two columns}."""
    pl = pipe_lefts(g)
    en = sorted(int(c) for r, c in zip(*np.nonzero(g == T.ENEMY_ID)))
    s, over = [0] * (len(pl) + 1), 0
    for c in en:
        if any(p <= c <= p + 1 for p in pl):
            over += 1
            continue
        s[sum(1 for p in pl if p + 1 < c)] += 1                       # number of pipes completely to the left of the enemy = its slot
    return {"pipes": len(pl), "enemies": len(en), "slots": s, "over": over, "pipe_cols": pl, "enemy_cols": en}


TILE_OF = {"enemy": [T.ENEMY_ID], "coin": [T.COIN], "cannon": [T.CANNON_TOP], "question block": [T.QBLOCK]}


def object_slots(g: np.ndarray, topic: str, pl: list[int]) -> list[int]:
    """Slot vector of one object kind (coins / enemies / cannon tiles): how many stand before pipe 1, between pipes, after the last (cells over a pipe are skipped)."""
    s = [0] * (len(pl) + 1)
    if topic == "floor gap":
        from text2mario.eval.count_audit import floor_gaps
        cols = floor_gaps(g)
    else:
        ids = TILE_OF[topic]
        cols = [int(c) for r, c in zip(*np.nonzero(np.isin(g, ids)))]
    for c in cols:
        if any(p <= c <= p + 1 for p in pl):
            continue
        s[sum(1 for p in pl if p + 1 < c)] += 1
    return s


def judge(g: np.ndarray, case: dict) -> dict:
    """case: pipes, enemies (totals) + slot rules: 'before' (slot 0), 'after' (last slot), 'between' ((i, n): n enemies between pipe i and i+1), 'only' = True means every other slot must be empty."""
    r = slots(g)
    ok_tot = r["pipes"] == case["pipes"] and r["enemies"] == case["enemies"]
    s, n = r["slots"], r["pipes"]
    checks = {"pipes": r["pipes"] == case["pipes"], "enemies": r["enemies"] == case["enemies"]}
    if "before" in case:
        checks["before"] = n >= 1 and s[0] == case["before"]
    if "after" in case:
        checks["after"] = n >= 1 and s[-1] == case["after"]
    for i, k in case.get("between", []):
        checks[f"between_{i}_{i + 1}"] = n > i and s[i] == k
    if case.get("exhaustive"):                                       # every enemy is accounted for by the stated slots
        stated = (case.get("before", 0) + case.get("after", 0) + sum(k for _, k in case.get("between", [])))
        checks["no_stray"] = r["over"] == 0 and sum(s) == stated and r["enemies"] == stated
    for topic, want in case.get("mix", {}).items():                  # several object kinds, each with its own exact slot vector (the user's 'N coins before, M after' style)
        got = object_slots(g, topic, r["pipe_cols"])
        checks[f"mix_{topic}"] = got == want
    if "gaps" in case:
        from text2mario.eval.count_audit import floor_gaps
        checks["gaps"] = len(floor_gaps(g)) == case["gaps"]
    ok = all(checks.values()) and (r["over"] == 0 or not case.get("exhaustive"))      # 'over a pipe' only matters when positions were asked for
    return {"checks": checks, "all": bool(ok), **r, "ok_tot": ok_tot}


CASES = {
    # --- plain counts (the "first level"): no positions
    "c_5p_4e": dict(text="make 5 pipes and 4 enemies", pipes=5, enemies=4),
    "c_4p_3e": dict(text="make 4 pipes and 3 enemies", pipes=4, enemies=3),
    "c_3p_3e_digits": dict(text="3 pipes and 3 enemies", pipes=3, enemies=3),
    # --- before / after with numbers
    "p_user_original": dict(text="put 3 pipes and 5 enemies, 3 enemies before the first pipe and the last 2 enemies after the last pipe", pipes=3, enemies=5, before=3, after=2, exhaustive=True),
    "p_4p_3e_1_2": dict(text="4 pipes and 3 enemies, 1 enemy before the first pipe and 2 enemies after the last pipe", pipes=4, enemies=3, before=1, after=2, exhaustive=True),
    "p_5p_4e_2_2": dict(text="5 pipes and 4 enemies, 2 enemies before the first pipe and 2 enemies after the last pipe", pipes=5, enemies=4, before=2, after=2, exhaustive=True),
    # --- 'all the enemies ...'
    "p_all_after": dict(text="make 4 enemies and 3 pipes, all the enemies after the last pipe", pipes=3, enemies=4, before=0, after=4, exhaustive=True),
    "p_all_before": dict(text="3 pipes and 3 enemies, all enemies before the first pipe", pipes=3, enemies=3, before=3, after=0, exhaustive=True),
    # --- ordinals (left to right): enemy #1 before pipe 1, enemy #2 after the last pipe => enemies #2..#n all after the last pipe
    "o_first_before_second_after": dict(text="5 pipes and 4 enemies, the first enemy before the first pipe and the second enemy after the last pipe", pipes=5, enemies=4, before=1, after=3, exhaustive=True),
    # --- between
    "b_one_between_rest_after": dict(text="4 pipes and 3 enemies, the first enemy between the first and second pipe and the other 2 enemies after the last pipe", pipes=4, enemies=3, between=[(1, 1)], after=2, exhaustive=True),
    # --- sentence styles added after reading realistic phrasings
    "e_one_before_each": dict(text="4 pipes and 4 enemies, 1 enemy before each pipe", pipes=4, enemies=4, before=1, between=[(1, 1), (2, 1), (3, 1)], after=0, exhaustive=True),
    "e_one_after_each": dict(text="3 pipes and 3 enemies, 1 enemy after each pipe", pipes=3, enemies=3, before=0, between=[(1, 1), (2, 1)], after=1, exhaustive=True),
    "e_between_each_pair": dict(text="4 pipes and 3 enemies, 1 enemy between each pair of pipes", pipes=4, enemies=3, before=0, between=[(1, 1), (2, 1), (3, 1)], after=0, exhaustive=True),
    "s_in_front_behind": dict(text="5 pipes and 4 enemies, 2 enemies in front of the first pipe and 2 behind the last pipe", pipes=5, enemies=4, before=2, after=2, exhaustive=True),
    "s_after_all_the_pipes": dict(text="5 pipes and 4 enemies but the enemies should come after all the pipes", pipes=5, enemies=4, before=0, after=4, exhaustive=True),
    "s_noun_omitted": dict(text="3 pipes, 2 enemies before the first and 1 after the last", pipes=3, enemies=3, before=2, after=1, exhaustive=True),
    "s_last_enemy_before": dict(text="3 pipes and 3 enemies, the last enemy before the first pipe", pipes=3, enemies=3, before=3, after=0, exhaustive=True),
    # --- minute detail: several object kinds, each with its own places (slot vectors are exact: [before 1st, between ..., after last])
    "m_coins_enemies": dict(text="3 pipes, 4 coins and 4 enemies, 2 coins before the first pipe, 2 coins after the last pipe, 1 enemy before the first pipe and 3 enemies after the last pipe",
                            pipes=3, enemies=4, mix={"coin": [2, 0, 0, 2], "enemy": [1, 0, 0, 3]}, asked=("coin",)),
    "m_coins_between": dict(text="3 pipes and 5 coins, 3 coins before the first pipe and 2 coins between the first and second pipe",
                            pipes=3, enemies=0, mix={"coin": [3, 2, 0, 0]}, asked=("coin",)),
    "m_kth_pipe": dict(text="4 pipes and 5 coins, 2 coins after the second pipe", pipes=4, enemies=0, mix={"coin": [0, 3, 2, 0, 0]}, asked=("coin",)),
    "m_enemies_kth": dict(text="3 pipes and 5 enemies, 2 enemies before the third pipe", pipes=3, enemies=5, mix={"enemy": [0, 0, 2, 3]}),
    "m_cannons": dict(text="2 pipes and 3 cannons, 2 cannons before the first pipe and 1 cannon after the last pipe", pipes=2, enemies=0, mix={"cannon": [2, 0, 1]}, asked=("cannon",)),
    # --- the user's own example style, exact numbers everywhere (stress: more objects than windows in a between part)
    "u_user_example": dict(text="5 pipes, 3 coins between the first and second pipe, 2 enemies between the third and fourth pipe and 1 enemy before the first pipe",
                           pipes=5, enemies=3, mix={"coin": [0, 3, 0, 0, 0, 0], "enemy": [1, 0, 0, 2, 0, 0]}, asked=("coin",)),
    "m_stretch_coins": dict(text="4 pipes and 3 coins between the first and second pipe", pipes=4, enemies=0, mix={"coin": [0, 3, 0, 0, 0]}, asked=("coin",)),
    "m_stretch_enemies": dict(text="4 pipes and 3 enemies between the second and third pipe", pipes=4, enemies=3, mix={"enemy": [0, 0, 3, 0, 0]}),
    "u_digits_numbers": dict(text="6 pipes, 4 coins between pipe 2 and pipe 3, 2 enemies between pipe 4 and pipe 5, 1 coin after the last pipe",
                             pipes=6, enemies=2, mix={"coin": [0, 0, 4, 0, 0, 0, 1], "enemy": [0, 0, 0, 0, 2, 0, 0]}, asked=("coin",)),
    "g_gaps_pipes": dict(text="3 pipes and 2 gaps", pipes=3, enemies=0, mix={}, gaps=2),
    "b_two_pipes_three_between": dict(text="two pipes, 3 enemies between them", pipes=2, enemies=3, between=[(1, 3)], before=0, after=0, exhaustive=True),
}


def wilson(k, n, z=1.96):
    if n == 0:
        return [0, 0]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0, c - h), 3), round(min(1, c + h), 3)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="pos")
    ap.add_argument("--seeds", type=int, default=6)
    ap.add_argument("--width", type=int, default=80)
    ap.add_argument("--cases", default="")
    ap.add_argument("--mode", choices=["fast", "full"], default="fast")
    ap.add_argument("--only-described", choices=["on", "off"], default="off", help="the app's 'Only what I describe' mode (every unmentioned kind ruled out)")
    a = ap.parse_args()
    out = ROOT / "reports" / "exact_count_eval" / a.label
    out.mkdir(parents=True, exist_ok=True)
    rp = out / "pos_rows.jsonl"
    done = {(r["case"], r["seed"], r["width"]) for r in map(json.loads, rp.read_text().splitlines())} if rp.exists() else set()
    svc = LevelService()
    names = [c for c in CASES if not a.cases or c in a.cases.split(",")]
    t_start = time.time()
    with open(rp, "a", encoding="utf-8") as f:
        for name in names:
            case = CASES[name]
            for i in range(a.seeds):
                seed = SEED_BASE + 100 * (sum(map(ord, name)) % 50) + i
                if (name, seed, a.width) in done:
                    continue
                t0 = time.time()
                try:
                    res = svc.run(case["text"], seed=seed, w=7.5, width=a.width, fast=(a.mode == "fast"), verify=True, only_described=(a.only_described == "on"))
                except ValueError as e:
                    row = {"case": name, "seed": seed, "width": a.width, "refused": str(e)[:300]}
                else:
                    g = np.array(res.level["raw_grid"], dtype=np.uint8)[:, LEAD:LEAD + a.width]
                    gd = np.array(res.level["display_grid"], dtype=np.uint8)[:, LEAD:LEAD + a.width]       # what the player sees
                    v = res.level["verification"]
                    j, jr = judge(gd, case), judge(g, case)
                    from text2mario.captions.detector import detect
                    asked = {"pipe", "enemy", "floor", "ceiling"} | set(case.get("asked", ())) | ({"coin line"} if "coin" in case.get("asked", ()) else set())
                    extras = sorted({d.topic for d in detect(gd) if not (d.topic in ("rectangular block cluster", "loose block") and min(r for r, _ in d.cells) >= gd.shape[0] - 2)} - asked)   # one-tile ground relief is terrain                    # kinds of objects in what the player sees that nobody asked for
                    row = {"case": name, "seed": seed, "width": a.width, "text": case["text"], "ok": j["all"], "ok_raw": jr["all"], "extras": extras, "checks": j["checks"],
                           "pipes": j["pipes"], "enemies": j["enemies"], "slots": j["slots"], "over": j["over"],
                           "app_says": v.get("adherence", {}).get("status"), "reason": v.get("reason"), "playable": v["status"],
                           "warnings": res.level["prompt"].get("warnings"), "grid": __import__("eval_exact_counts").ascii_grid(g), "display": __import__("eval_exact_counts").ascii_grid(gd), "canonical": res.level["prompt"]["canonical"],
                           "seconds": round(time.time() - t0, 1)}
                f.write(json.dumps(row) + "\n")
                f.flush()
            print(f"[{time.time() - t_start:6.0f}s] {name}", flush=True)
    summarise(out, names, a)


def summarise(out: Path, names, a):
    rows = [json.loads(x) for x in (out / "pos_rows.jsonl").read_text().splitlines()]
    by = defaultdict(list)
    for r in rows:
        by[(r["case"], r["width"])].append(r)
    lines = [f"# Position evaluation ({a.label}, mode {a.mode})", "",
             "Independent judge on the RAW level. `ok` = every stated count and slot exact and no enemy standing over a pipe. 'app says met' = what the app itself reported.", "",
             "| case | width | n | refused | ok | app says met | app met but judge fails | levels with an unrequested object | median s | typical slots (pipes: enemies per gap) |", "|---|---|---|---|---|---|---|---|---|---|"]
    for (name, w), rs in sorted(by.items()):
        ok_rows = [r for r in rs if "refused" not in r]
        k = sum(r["ok"] for r in ok_rows)
        met = sum(r["app_says"] == "met" for r in ok_rows)
        lie = sum(r["app_says"] == "met" and not r["ok"] for r in ok_rows)
        ex = ok_rows[0]["slots"] if ok_rows else "-"
        lines.append(f"| {name} | {w} | {len(rs)} | {len(rs) - len(ok_rows)} | {k}/{len(ok_rows)} {wilson(k, len(ok_rows))} | {met} | {lie} | "
                     f"{sum(bool(r.get('extras')) for r in ok_rows)}/{len(ok_rows)} | {np.median([r['seconds'] for r in ok_rows]) if ok_rows else '-'} | {ex} |")
    (out / "POSITIONS.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
