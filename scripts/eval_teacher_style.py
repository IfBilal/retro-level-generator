"""Natural, teacher-style sentences (written by hand, NOT generated from templates) with the expected result written next to each.

Explain-me:
  What: ~90 sentences the way a person types them (casual wording, typos, capitals, 'then', synonyms, positions, negations, impossible or unsupported asks).  Each case states what the level
        MUST contain: totals ('counts'), per-place vectors ('slots', before pipe 1 / between pipes / after the last), left-to-right order of kinds ('order'), or that it must be refused /
        flagged ('refuse').  The level the player sees is read by a judge that does not use the parser.  A case is right only if the level has exactly that, or the app said clearly it cannot.
  In/Out: -> reports/exact_count_eval/<label>/teacher_rows.jsonl (resumable) and TEACHER.md.   Try: python scripts/eval_teacher_style.py --label try --limit 10
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from text2mario.utils.env import bootstrap_env  # noqa: E402

bootstrap_env()
from eval_positions import object_slots, pipe_lefts  # noqa: E402

from text2mario.app.service import LevelService  # noqa: E402
from text2mario.data import tiles as T  # noqa: E402
from text2mario.eval.count_audit import floor_gaps  # noqa: E402
from text2mario.generate.framing import LEAD  # noqa: E402

KINDS = ["enemy", "coin", "cannon", "question block"]


def C(text, **counts):            # totals only (kinds not listed must be absent)
    return dict(text=text, counts=counts)


def S(text, pipes, **slots):      # exact per-place vectors
    return dict(text=text, pipes=pipes, slots=slots)


def O(text, order, **counts):     # left-to-right order of kinds + totals
    return dict(text=text, order=order, counts=counts)


def G(text, **ranges):            # vague words: the total must fall in the word's range (a few = 3-4, several = 5-9, a couple = 2 ...)
    return dict(text=text, ranges=ranges)


def R(text, why="refuse"):        # must be refused or clearly flagged, never silently built differently
    return dict(text=text, refuse=why)


CASES = [
    # --- plain counts, casual wording
    C("make a level with 3 pipes", pipe=3),
    C("I want exactly 4 pipes and 2 goombas", pipe=4, enemy=2),
    C("give me five pipes", pipe=5),
    C("a level with 2 pipes, 3 coins and 1 enemy", pipe=2, coin=3, enemy=1),
    C("one pipe and one enemy please", pipe=1, enemy=1),
    C("Level with 6 coins", coin=6),
    C("3 Goombas", enemy=3),
    C("two cannons and a pipe", cannon=2, pipe=1),
    C("4 question blocks", **{"question block": 4}),
    C("a level with 7 coins and 2 question blocks", coin=7, **{"question block": 2}),
    C("exactly one pipe, exactly two enemies, exactly three coins", pipe=1, enemy=2, coin=3),
    C("5 enemies and 5 pipes", enemy=5, pipe=5),
    C("i want 2 koopas and 2 tubes", enemy=2, pipe=2),
    C("3 warp pipes", pipe=3),
    C("make it with 10 coins", coin=10),
    C("4 bad guys, 2 pipes", enemy=4, pipe=2),
    C("2 pipes 3 enemies 4 coins", pipe=2, enemy=3, coin=4),
    C("one cannon", cannon=1),
    C("six enemies", enemy=6),
    C("no pipes and 3 enemies", enemy=3),
    C("3 coins but no enemies", coin=3),
    C("flat level with 2 pipes", pipe=2),
    C("a flat level", ),
    C("empty level", ),
    # --- positions (before / after / between), casual
    S("3 pipes and 2 enemies, 2 enemies before the first pipe", 3, enemy=[2, 0, 0, 0]),
    S("4 pipes, put 2 coins after the last pipe", 4, coin=[0, 0, 0, 0, 2]),
    S("3 pipes with 1 enemy between the first and second pipe", 3, enemy=[0, 1, 0, 0]),
    S("5 pipes, 3 coins between pipe 2 and pipe 3", 5, coin=[0, 0, 3, 0, 0, 0]),
    S("3 pipes and 4 enemies, 1 enemy before the first pipe and 3 enemies after the last pipe", 3, enemy=[1, 0, 0, 3]),
    S("2 pipes, 2 enemies in front of the first pipe and 1 enemy behind the last pipe", 2, enemy=[2, 0, 1]),
    S("4 pipes and 3 coins, 1 coin before each of the first three pipes", 4, coin=[1, 1, 1, 0, 0]),
    S("3 pipes, 2 enemies between the second and third pipe", 3, enemy=[0, 0, 2, 0]),
    S("4 pipes: 2 coins before pipe 1, 1 enemy between pipe 3 and pipe 4", 4, coin=[2, 0, 0, 0, 0], enemy=[0, 0, 0, 1, 0]),
    S("3 pipes, 1 cannon before the first pipe and 2 coins after the last pipe", 3, cannon=[1, 0, 0, 0], coin=[0, 0, 0, 2]),
    S("2 pipes and 3 question blocks, all question blocks between the pipes", 2, **{"question block": [0, 3, 0]}),
    S("5 pipes, 1 enemy after every pipe", 5, enemy=[0, 1, 1, 1, 1, 1]),
    S("3 pipes and 3 enemies, one enemy before each pipe", 3, enemy=[1, 1, 1, 0]),
    S("4 pipes, 2 enemies between the 1st and 2nd pipe, 2 coins between the 3rd and 4th pipe", 4, enemy=[0, 2, 0, 0, 0], coin=[0, 0, 0, 2, 0]),
    S("3 pipes and 1 enemy right before the first pipe", 3, enemy=[1, 0, 0, 0]),
    S("2 pipes and 5 coins, 5 coins between them", 2, coin=[0, 5, 0]),
    S("4 pipes, 3 enemies before the first pipe, 2 enemies after the last pipe", 4, enemy=[3, 0, 0, 0, 2]),
    S("3 pipes and 2 coins before the second pipe", 3, coin=[0, 2, 0, 0]),
    S("6 pipes, 1 coin between each pair of pipes", 6, coin=[0, 1, 1, 1, 1, 1, 0]),
    S("2 pipes, one goomba before the first pipe, one koopa after the second pipe", 2, enemy=[1, 0, 1]),
    # --- order with 'then'
    O("a pipe, then 3 coins, then 2 enemies", ["pipe", "coin", "enemy"], pipe=1, coin=3, enemy=2),
    O("2 enemies then 2 pipes", ["enemy", "pipe"], enemy=2, pipe=2),
    O("3 coins followed by a cannon", ["coin", "cannon"], coin=3, cannon=1),
    O("2 pipes, then 2 coins, then 1 cannon", ["pipe", "coin", "cannon"], pipe=2, coin=2, cannon=1),
    O("start with 2 enemies, then 3 pipes", ["enemy", "pipe"], enemy=2, pipe=3),
    O("1 pipe and after that 4 coins", ["pipe", "coin"], pipe=1, coin=4),
    O("flat ground with a cannon, then 2 pipes, then 3 coins", ["cannon", "pipe", "coin"], cannon=1, pipe=2, coin=3),
    # --- phrasing noise / typos / caps
    C("MAKE 3 PIPES AND 2 ENEMIES", pipe=3, enemy=2),
    C("3 pipes and 2 enemys", pipe=3, enemy=2),
    C("  two   pipes ,  three coins  ", pipe=2, coin=3),
    C("Please generate a level that has 2 pipes and 4 coins.", pipe=2, coin=4),
    C("Can you make 3 enemies and 1 pipe for me?", enemy=3, pipe=1),
    C("level: 2 pipes; 3 coins; 1 enemy", pipe=2, coin=3, enemy=1),
    C("3 pipes, 2 enemies, and 5 coins!", pipe=3, enemy=2, coin=5),
    C("a level with two pipes and also one cannon", pipe=2, cannon=1),
    C("just 2 pipes", pipe=2),
    C("only 3 coins", coin=3),
    # --- batch 2: other shapes a teacher may try
    C("2 pipes and 2 enemies and 2 coins and 2 cannons", pipe=2, enemy=2, coin=2, cannon=2),
    C("I'd like a level that contains four pipes, two goombas and six coins", pipe=4, enemy=2, coin=6),
    C("level with 1 pipe 1 coin 1 enemy 1 cannon 1 question block", pipe=1, coin=1, enemy=1, cannon=1, **{"question block": 1}),
    C("zero pipes and 4 enemies", enemy=4),
    C("8 coins, no enemies, no pipes", coin=8),
    C("9 coins", coin=9),
    C("three tubes and three bad guys", pipe=3, enemy=3),
    C("one koopa, one goomba, one pipe", enemy=2, pipe=1),
    C("a pipe", pipe=1),
    S("3 pipes and 3 enemies, 1 enemy before the first pipe, 1 enemy between the first and second pipe and 1 enemy after the last pipe", 3, enemy=[1, 1, 0, 1]),
    S("4 pipes and 6 coins, 3 coins between the first and second pipe and 3 coins between the third and fourth pipe", 4, coin=[0, 3, 0, 3, 0]),
    S("2 pipes, 1 enemy before the first pipe, 1 coin between them, 1 cannon after the last pipe", 2, enemy=[1, 0, 0], coin=[0, 1, 0], cannon=[0, 0, 1]),
    S("5 pipes: 1 coin before pipe 1, 1 coin before pipe 3, 1 coin after pipe 5", 5, coin=[1, 0, 1, 0, 0, 1]),
    S("3 pipes, then 2 enemies after the last pipe", 3, enemy=[0, 0, 0, 2]),
    S("3 pipes and 2 coins, both coins before the first pipe", 3, coin=[2, 0, 0, 0]),
    S("4 pipes, and the 2 enemies go right after the last pipe", 4, enemy=[0, 0, 0, 0, 2]),
    S("2 pipes. 2 coins before the first pipe. 3 enemies after the last pipe.", 2, coin=[2, 0, 0], enemy=[0, 0, 3]),
    O("2 coins then 1 pipe then 2 enemies", ["coin", "pipe", "enemy"], coin=2, pipe=1, enemy=2),
    C("2 coins, 1 pipe, then 2 enemies", coin=2, pipe=1, enemy=2),
    O("first a cannon, then 2 coins, then 2 pipes", ["cannon", "coin", "pipe"], cannon=1, coin=2, pipe=2),
    # --- ask for gaps
    dict(text="floor with 2 gaps", gaps=2),
    dict(text="3 pits", gaps=3),
    dict(text="a flat level with 2 pipes and no gaps", counts=dict(pipe=2), gaps=0),
    # --- impossible / unsupported / ambiguous: must be refused or flagged, never silently different
    R("a castle with lava"),
    R("make a level like world 1-1"),
    R("3 pipes and then the 4th pipe is gone"),
    R("2 pipes with the third enemy before the fifth pipe"),
    R("lots of enemies"),
    R("100 pipes"),
    R("between 2 and 4 pipes"),
    R("at most 3 enemies"),
    R("enemies on top of the pipes"),
    R("a hard level"),
    R("ice level with snowmen"),
    R("5 pipes and 3 enemies between the first and last pipe"),
    R(""),
    R("asdfgh qwerty"),
]


def judge(case, display, n_pipes_expected=None):
    g = np.asarray(display)
    pl = pipe_lefts(g)
    out = {"pipes_found": len(pl)}
    ok = True
    if "slots" in case:
        ok = ok and len(pl) == case["pipes"]
        for k in KINDS:
            want = case["slots"].get(k, [0] * (case["pipes"] + 1))
            got = object_slots(g, k, pl)
            out[k] = got
            ok = ok and got == want
    if "counts" in case:
        want = case["counts"]
        ok = ok and len(pl) == want.get("pipe", 0)
        tot = {"enemy": int((g == T.ENEMY_ID).sum()), "coin": int((g == T.COIN).sum()), "cannon": len(set(zip(*np.nonzero(g == T.CANNON_TOP)))),
               "question block": int(np.isin(g, [T.QBLOCK, T.QEMPTY]).sum())}
        out["totals"] = tot
        for k in KINDS:
            ok = ok and tot[k] == want.get(k, 0)
    if "ranges" in case:
        tot = {"enemy": int((g == T.ENEMY_ID).sum()), "coin": int((g == T.COIN).sum()), "pipe": len(pl)}
        out["totals"] = tot
        for k, (lo, hi) in case["ranges"].items():
            ok = ok and lo <= tot[k] <= hi
        ok = ok and all(tot[k] == 0 for k in tot if k not in case["ranges"])
    if "gaps" in case:
        gaps = len(floor_gaps(g))
        out["gaps"] = gaps
        ok = ok and gaps == case["gaps"]
    if "order" in case:
        cols = {"pipe": pl, "enemy": [int(c) for r, c in zip(*np.nonzero(g == T.ENEMY_ID))], "coin": [int(c) for r, c in zip(*np.nonzero(g == T.COIN))],
                "cannon": [int(c) for r, c in zip(*np.nonzero(g == T.CANNON_TOP))]}
        seq = case["order"]
        for a, b in zip(seq, seq[1:]):
            if cols[a] and cols[b] and not (max(cols[a]) < min(cols[b]) + (1 if a == "pipe" else 0)):
                ok = False
        out["order_cols"] = {k: (min(v), max(v)) if v else None for k, v in cols.items() if k in seq}
    return bool(ok), out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="teacher")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seeds", type=int, default=2)
    a = ap.parse_args()
    out = ROOT / "reports" / "exact_count_eval" / a.label
    out.mkdir(parents=True, exist_ok=True)
    f = out / "teacher_rows.jsonl"
    done = {(json.loads(l)["i"], json.loads(l)["seed"]) for l in f.open()} if f.exists() else set()
    svc = LevelService()
    cases = CASES[: a.limit] if a.limit else CASES
    for i, case in enumerate(cases):
        for s in range(a.seeds):
            seed = 1234 + 17 * s
            if (i, seed) in done:
                continue
            row = {"i": i, "seed": seed, "text": case["text"], "expect": {k: v for k, v in case.items() if k != "text"}}
            t0 = time.time()
            try:
                res = svc.run(case["text"], seed=seed, w=7.5, width=48, fast=True, verify=True, auto_widen=True, only_described=True)
                lv = res.level
                w = lv["size"]["cols"] - LEAD - 5 if "size" in lv else None
                shown = np.array(lv["display_grid"], dtype=np.uint8)
                a_ = (lv["verification"].get("adherence") or {})
                unf = []
                try:
                    from text2mario.app.service import unfollowed_notes
                    unf = unfollowed_notes(svc.preview(case["text"]))
                except Exception:
                    pass
                row.update({"status": "built", "app_says": a_.get("status"), "notes": res.notes, "unfollowed": unf, "seconds": round(time.time() - t0, 1)})
                if "refuse" in case:
                    row["ok"] = bool(unf) or a_.get("status") in (None, "not_applicable", "unmet")      # built from a flagged / not-understood sentence: acceptable only if the page says so
                else:
                    # judge the content columns only (strip the 3-column lead and the end-of-level template)
                    cols = lv["size"]["cols"]
                    content = shown[:, LEAD:LEAD + (cols - LEAD - 6 if cols > LEAD + 6 else cols)]
                    ok, det = judge(case, shown[:, LEAD:])
                    row.update({"ok": ok, "judge": det})
            except ValueError as e:
                row.update({"status": "refused", "reason": str(e)[:200], "ok": "refuse" in case})
            with f.open("a") as fh:
                fh.write(json.dumps(row) + "\n")
            print(i, row["status"], row["ok"], case["text"][:60], flush=True)
    rows = [json.loads(l) for l in f.open()]
    good = sum(bool(r["ok"]) for r in rows)
    L = [f"# Teacher-style sentences ({a.label})", "", f"{len(rows)} runs ({len(cases)} sentences x {a.seeds} seeds); **right: {good}/{len(rows)}**", "", "## Not right", ""]
    for r in rows:
        if not r["ok"]:
            L.append(f"- `{r['text']}` seed {r['seed']} status={r['status']} app={r.get('app_says')} judge={json.dumps(r.get('judge'))[:240]} reason={r.get('reason', '')[:100]}")
    (out / "TEACHER.md").write_text("\n".join(L) + "\n")
    print("\n".join(L[:3]))


if __name__ == "__main__":
    main()
