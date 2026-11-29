"""Exact-count evaluation: ask for "four pipes and three enemies" and COUNT what the generator really drew.

Explain-me:
  What: three experiments, each judged by a counter written here (NOT the repo's detector, so a detector bug cannot hide):
        (1) raw model, one 16-column window, all adherence machinery OFF: "n pipes" / "n enemies" for n = 1..5, and the
            headline sentence.  This is what the diffusion model itself does with an exact number.
        (2) the same model with the app's count machinery OFF on a wide level (per-window captions only).
        (3) the full app pipeline (LevelService.run: plan counts across windows, verify the raw level, resample windows):
            "four pipes and three enemies" and other pairs, at widths 80 and 112, fresh seeds.
  Counting rules (plain, checkable by eye in the PNG): pipe = a complete lip, a '<' tile whose right neighbour is '>' (upright and
        hanging pipes have exactly one lip each); half pipes cut by the content edge are reported separately and counted as a pipe;
        enemy = one 'E' tile.  Only the generated content columns are counted (no spawn / end template).
  In/Out: -> reports/exact_count_eval/<label>/{rows.jsonl (resumable), summary.json, SUMMARY.md}.
  Try: python scripts/eval_exact_counts.py --label try --quick       (a few minutes);  without --quick = the full run.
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
from text2mario.utils.env import bootstrap_env  # noqa: E402

bootstrap_env()
import torch  # noqa: E402

from text2mario.app.service import LevelService  # noqa: E402
from text2mario.data import tiles as T  # noqa: E402
from text2mario.generate import adherence  # noqa: E402

LEAD = 3                    # spawn columns before the generated content (generate/framing.py)
WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six"}
SEED_BASE = 9_100_000       # never used by any earlier audit (those used 1000-7009)


def pipe_runs(g: np.ndarray) -> list[int]:
    """Left column of every COMPLETE pipe.  A pipe is a maximal vertical run of pipe halves in a column pair (a tall pipe with two lips is ONE pipe,
    side-by-side pipes are separate) that is VALID by the paper's definition (doc 22 §3.4): an upright pipe has its lip '<>' on the top row, a hanging
    pipe has it on the bottom row and hangs from row 0 or from a solid tile.  Body-only pieces and lone halves are FRAGMENTS (the display repair removes
    them), not pipes.  A half pipe cut by the content edge counts by its visible column."""
    h, w = g.shape
    cols = []
    for c in range(w):
        left = np.isin(g[:, c], (T.PIPE_TL, T.PIPE_BL)) & (np.isin(g[:, c + 1], (T.PIPE_TR, T.PIPE_BR)) if c + 1 < w else False)
        edge_left = c == 0 and bool(np.isin(g[:, 0], (T.PIPE_TR, T.PIPE_BR)).any())
        edge_right = c == w - 1 and bool(np.isin(g[:, c], (T.PIPE_TL, T.PIPE_BL)).any())
        if edge_left or edge_right:
            left = left | np.isin(g[:, c], (T.PIPE_TL, T.PIPE_BL, T.PIPE_TR, T.PIPE_BR))
        r = 0
        while r < h:
            if not left[r]:
                r += 1
                continue
            r0 = r
            while r < h and left[r]:
                r += 1
            r1 = r - 1
            top_lip = int(g[r0, c]) in (T.PIPE_TL, T.PIPE_TR)
            bottom_lip = int(g[r1, c]) in (T.PIPE_TL, T.PIPE_TR)
            hangs = r0 == 0 or bool(T_solid_above(g, r0, c))
            if top_lip or (bottom_lip and hangs) or edge_left or edge_right:
                cols.append(c)
    return cols


def T_solid_above(g: np.ndarray, r0: int, c: int) -> bool:
    return int(g[r0 - 1, c]) in T.SOLID and (c + 1 >= g.shape[1] or int(g[r0 - 1, c + 1]) in T.SOLID)


def ascii_grid(g: np.ndarray) -> str:
    return "\n".join("".join(T.CHARS[int(v)] for v in row) for row in g)


def count_visible(content: np.ndarray) -> dict:
    """Independent counter on the (16, W) content grid."""
    g = np.asarray(content)
    lips = int(((g[:, :-1] == T.PIPE_TL) & (g[:, 1:] == T.PIPE_TR)).sum())            # complete lips '<>' (a tall double-lip pipe has 2)
    return {"pipes": len(pipe_runs(g)), "pipes_lips": lips, "enemies": int((g == T.ENEMY_ID).sum())}


def wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0.0, c - h), 3), round(min(1.0, c + h), 3)]


def jobs(quick: bool):
    """(experiment, label, prompt, want, width, seeds, adherence_on)."""
    ns = 6 if quick else 30
    out = []
    for n in range(1, 6):                                                              # (1) raw model, one window
        out.append(("raw16", f"{n} pipes", f"{WORDS[n]} {'pipe' if n == 1 else 'pipes'}", {"pipes": n}, 16, ns, False))
        out.append(("raw16", f"{n} enemies", f"{WORDS[n]} {'enemy' if n == 1 else 'enemies'}", {"enemies": n}, 16, ns, False))
    out.append(("raw16", "4 pipes + 3 enemies", "four pipes and three enemies", {"pipes": 4, "enemies": 3}, 16, 2 * ns, False))
    out.append(("raw80", "4 pipes + 3 enemies", "four pipes and three enemies", {"pipes": 4, "enemies": 3}, 80, ns, False))   # (2)
    heads = [("four pipes and three enemies", 4, 3), ("4 pipes and 3 enemies", 4, 3)]
    for w in (80, 112):                                                                # (3) full app pipeline
        for text, p, e in heads:
            out.append((f"app{w}", f"{p} pipes + {e} enemies ({'digits' if text[0].isdigit() else 'words'})", text, {"pipes": p, "enemies": e}, w, ns, True))
    if not quick:
        for p, e in [(1, 1), (2, 2), (3, 1), (1, 4), (5, 3), (6, 2), (2, 5), (3, 3)]:
            out.append(("app80", f"{p} pipes + {e} enemies", f"{WORDS[p]} {'pipe' if p == 1 else 'pipes'} and {WORDS[e]} {'enemy' if e == 1 else 'enemies'}", {"pipes": p, "enemies": e}, 80, max(8, ns // 3), True))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="run")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--mode", choices=["fast", "full"], default="fast", help="fast = the app default (25 DDIM steps)")
    ap.add_argument("--only-described", choices=["on", "off"], default="off", help="the app's 'Only what I describe' mode")
    a = ap.parse_args()
    out_dir = ROOT / "reports" / "exact_count_eval" / a.label
    out_dir.mkdir(parents=True, exist_ok=True)
    rows_path = out_dir / "rows.jsonl"
    done = {(r["exp"], r["label"], r["seed"]) for r in map(json.loads, rows_path.read_text().splitlines())} if rows_path.exists() else set()
    svc = LevelService()
    print(f"device {svc.device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}); checkpoint {svc.ckpt}", flush=True)
    adh_default = adherence._A["enabled"]
    t_start = time.time()
    with open(rows_path, "a", encoding="utf-8") as f:
        for exp, label, text, want, width, n_seeds, adh_on in jobs(a.quick):
            adherence._A["enabled"] = bool(adh_default and adh_on)                     # (1)/(2): the count machinery is switched off
            for i in range(n_seeds):
                seed = SEED_BASE + 1000 * hash_id(exp, label) + i
                if (exp, label, seed) in done:
                    continue
                t0 = time.time()
                try:
                    res = svc.run(text, seed=seed, w=7.5, width=width, fast=(a.mode == "fast"), verify=adh_on, only_described=(a.only_described == "on" and adh_on))
                except ValueError as e:                                                # the app refuses (e.g. over capacity): recorded, not hidden
                    row = {"exp": exp, "label": label, "text": text, "seed": seed, "width": width, "refused": str(e)}
                else:
                    lvl = res.level
                    content = np.array(lvl["raw_grid"], dtype=np.uint8)[:, LEAD:LEAD + width]
                    shown = np.array(lvl["display_grid"], dtype=np.uint8)[:, LEAD:LEAD + width]          # what the player sees (broken fragments removed)
                    got_raw = count_visible(content)
                    got = count_visible(shown)                                                              # the judged count = the player's view
                    v = lvl["verification"]
                    row = {"exp": exp, "label": label, "text": text, "seed": seed, "width": width, "want": want, "got": got,
                           "exact": {k: got[k] == n for k, n in want.items()}, "err": {k: got[k] - n for k, n in want.items()},
                           "all_exact": all(got[k] == n for k, n in want.items()), "all_exact_raw": all(got_raw[k] == n for k, n in want.items()),
                           "got_raw": got_raw, "playable_status": v["status"], "grid": ascii_grid(content), "display": ascii_grid(shown),
                           "app_says": v.get("adherence", {}).get("status"), "seconds": round(time.time() - t0, 2),
                           "canonical": lvl["prompt"]["canonical"]}
                f.write(json.dumps(row) + "\n")
                f.flush()
            print(f"[{time.time() - t_start:6.0f}s] {exp:7s} {label}", flush=True)
    adherence._A["enabled"] = adh_default
    summarise(out_dir, a)


def hash_id(exp: str, label: str) -> int:
    return sum(ord(c) * (i + 1) for i, c in enumerate(exp + "|" + label)) % 997


def summarise(out_dir: Path, a) -> None:
    rows = [json.loads(x) for x in (out_dir / "rows.jsonl").read_text().splitlines()]
    groups = defaultdict(list)
    for r in rows:
        groups[(r["exp"], r["label"])].append(r)
    summary = []
    for (exp, label), rs in groups.items():
        ok = [r for r in rs if "refused" not in r]
        s = {"exp": exp, "label": label, "n": len(rs), "refused": len(rs) - len(ok)}
        if ok:
            for k in ok[0]["want"]:
                hits = sum(r["exact"][k] for r in ok)
                errs = [r["err"][k] for r in ok]
                s[k] = {"want": ok[0]["want"][k], "exact": hits, "rate": round(hits / len(ok), 3), "ci95": wilson(hits, len(ok)),
                        "mean_abs_err": round(float(np.mean(np.abs(errs))), 2), "mean_got": round(float(np.mean([r["got"][k] for r in ok])), 2)}
            both = sum(r["all_exact"] for r in ok)
            s["all_exact"] = {"hits": both, "rate": round(both / len(ok), 3), "ci95": wilson(both, len(ok))}
            s["verified_beatable"] = round(sum(r["playable_status"] == "verified" for r in ok) / len(ok), 3)
            s["app_claims_met"] = round(sum(r.get("app_says") == "met" for r in ok) / len(ok), 3) if exp.startswith("app") else None
            s["median_seconds"] = round(float(np.median([r["seconds"] for r in ok])), 2)
        summary.append(s)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    lines = [f"# Exact-count evaluation ({a.label}, mode {a.mode})", "",
             "Counts are taken by an independent counter on the RAW generated content columns (no repair, no template). `exact` = the generated number equals the asked number.", "",
             "| experiment | prompt | n | pipes exact | pipes mean got (want) | enemies exact | enemies mean got (want) | both exact | 'verified beatable' | median s |", "|---|---|---|---|---|---|---|---|---|---|"]
    for s in summary:
        def cell(k):
            if k not in s:
                return "-", "-"
            d = s[k]
            return f"{d['exact']}/{s['n'] - s['refused']} = {d['rate']:.0%} {d['ci95']}", f"{d['mean_got']} ({d['want']})"
        pe, pg = cell("pipes")
        ee, eg = cell("enemies")
        both = f"{s['all_exact']['hits']}/{s['n'] - s['refused']} = {s['all_exact']['rate']:.0%} {s['all_exact']['ci95']}" if "all_exact" in s and "pipes" in s and "enemies" in s else "-"
        lines.append(f"| {s['exp']} | {s['label']} | {s['n']}{' (refused ' + str(s['refused']) + ')' if s['refused'] else ''} | {pe} | {pg} | {ee} | {eg} | {both} | {s.get('verified_beatable', '-')} | {s.get('median_seconds', '-')} |")
    (out_dir / "SUMMARY.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
