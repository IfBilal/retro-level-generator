"""Root-cause experiments on the frozen model: where do wrong counts come from?  (data, text encoder, guidance, model)

Explain-me:
  E1  DATA vs MODEL: for each caption bucket ("one enemy", "two enemies", "a few enemies", "several enemies", the same for pipes) compare the number of
      objects in the REAL training windows that carry that caption with the number the model draws for the same caption (one 16-column window, w = 7.5).
      If the model's distribution is wider / shifted compared with the data, the error is the model's; if the data itself spans a range ("a few" = 3-4),
      the error is in the caption vocabulary.
  E2  GUIDANCE: exact-count rate of a window vs the CFG scale w in {1, 2, 3, 5, 7.5, 10} for "full floor. N pipes." / "N enemies." (N = 1..4).
  E3  STRUCTURE: floating enemies (no solid tile under them), pipe fragments and tall double-lip pipes in generated windows vs the same in real windows.
  Counting uses the independent counter of scripts/eval_exact_counts.py (not the repo detector).
  In/Out: -> reports/exact_count_eval/rca/{rca.json, RCA_TABLES.md}.   Try: python scripts/rca_model.py --n 60
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from text2mario.utils.env import bootstrap_env  # noqa: E402

bootstrap_env()
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from eval_exact_counts import count_visible, pipe_runs  # noqa: E402
from text2mario.app.service import LevelService  # noqa: E402
from text2mario.captions.grammar import counted_phrase, plural  # noqa: E402
from text2mario.data import tiles as T  # noqa: E402
from text2mario.generate.full_level import sample_window  # noqa: E402

def bucket_phrase(bucket: str, noun: str) -> str:
    """Canonical caption phrase of a bucket ('a few enemies', 'one pipe'): plurals come from the project grammar, never typed by hand."""
    return f"{bucket} {noun if bucket == 'one' else plural(noun)}"


def draw(svc, caption, w, n, seed0, steps=25):
    out = []
    for i in range(n):
        out.append(sample_window(svc.bundle, caption, w, steps, 0, seed0 + i, None, svc.device))
    return np.stack(out)


def hist(counts, hi=12):
    c = Counter(counts)
    tot = sum(c.values())
    return {k: round(c.get(k, 0) / tot, 3) for k in range(hi + 1) if c.get(k, 0)}


def structure(g: np.ndarray) -> dict:
    enemies = list(zip(*np.nonzero(g == T.ENEMY_ID)))
    floating = sum(1 for r, c in enemies if r + 1 >= 16 or int(g[r + 1, c]) not in T.SOLID)
    lips = int(((g[:, :-1] == T.PIPE_TL) & (g[:, 1:] == T.PIPE_TR)).sum())
    runs = len(pipe_runs(g))
    half = int((g == T.PIPE_TL).sum() - ((g[:, :-1] == T.PIPE_TL) & (g[:, 1:] == T.PIPE_TR)).sum()
               + (g == T.PIPE_TR).sum() - ((g[:, :-1] == T.PIPE_TL) & (g[:, 1:] == T.PIPE_TR)).sum())
    return {"enemies": len(enemies), "floating_enemies": floating, "lips": lips, "pipe_runs": runs, "stacked_lips": max(lips - runs, 0), "orphan_lip_halves": half}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--out", default="rca")
    a = ap.parse_args()
    out = ROOT / "reports" / "exact_count_eval" / a.out
    out.mkdir(parents=True, exist_ok=True)
    svc = LevelService()
    df = pd.read_parquet(ROOT / "data/processed/index.parquet")
    scenes = np.load(ROOT / "data/processed/scenes_u8.npy")
    from text2mario.data import splits
    S = splits.load()
    train_levels = set(S["splits"]["train"])
    tr = df[df.level_id.isin(train_levels)]
    res = {"E1": {}, "E2": {}, "E3": {}}

    # ---- E1: data vs model, per caption bucket
    for noun, col in (("enemy", "q_enemy"), ("pipe", "q_pipe")):
        for bucket, code in (("one", 1), ("two", 2), ("a few", 3), ("several", 4)):
            rows = tr[tr[col] == code]
            if len(rows) < 20:
                continue
            ctr = [(count_visible(scenes[i])["enemies" if noun == "enemy" else "pipes"]) for i in rows.idx.to_numpy()[:600]]
            caption = "full floor. " + bucket_phrase(bucket, noun) + "."
            m = draw(svc, caption, 7.5, a.n, 9_500_000)
            mc = [count_visible(g)["enemies" if noun == "enemy" else "pipes"] for g in m]
            res["E1"][f"{bucket} {noun}"] = {"caption": caption, "n_data": len(ctr), "data_mean": round(float(np.mean(ctr)), 2), "data_hist": hist(ctr),
                                             "n_model": len(mc), "model_mean": round(float(np.mean(mc)), 2), "model_hist": hist(mc)}
            print("E1", bucket, noun, "data", res["E1"][f"{bucket} {noun}"]["data_mean"], "model", res["E1"][f"{bucket} {noun}"]["model_mean"], flush=True)

    # ---- E2: exact-count rate vs guidance scale
    for noun in ("pipe", "enemy"):
        for n in (1, 2, 3, 4):
            cap = "full floor. " + counted_phrase(noun, n) + "."                    # 'one pipe', 'two pipes', 'three enemies' ...
            for w in (1.0, 2.0, 3.0, 5.0, 7.5, 10.0):
                m = draw(svc, cap, w, a.n, 9_600_000 + 1000 * n)
                mc = [count_visible(g)["enemies" if noun == "enemy" else "pipes"] for g in m]
                res["E2"][f"{noun} n={n} w={w}"] = {"exact": round(float(np.mean([c == n for c in mc])), 3), "mean": round(float(np.mean(mc)), 2), "caption": cap}
        print("E2 done", noun, flush=True)

    # ---- E3: structure quality, generated windows vs real windows
    real = [structure(scenes[i]) for i in tr.idx.to_numpy()[::25]]
    gen = [structure(g) for g in draw(svc, "full floor. two pipes. a few enemies.", 7.5, a.n, 9_700_000)]
    def agg(rs):
        e = sum(r["enemies"] for r in rs)
        return {"windows": len(rs), "enemies": e, "floating_enemy_share": round(sum(r["floating_enemies"] for r in rs) / max(e, 1), 3),
                "windows_with_stacked_lips": round(float(np.mean([r["stacked_lips"] > 0 for r in rs])), 3),
                "windows_with_orphan_halves": round(float(np.mean([r["orphan_lip_halves"] > 0 for r in rs])), 3)}
    res["E3"] = {"real_train_windows": agg(real), "generated_windows": agg(gen)}
    print("E3", res["E3"], flush=True)

    (out / "rca.json").write_text(json.dumps(res, indent=1) + "\n")
    L = ["# Root-cause experiments (frozen model, one 16-column window, fast mode)", "",
         "## E1  Data vs model: objects per window for the same caption", "", "| caption | real windows: mean (n) | real distribution | model: mean (n) | model distribution |", "|---|---|---|---|---|"]
    for k, v in res["E1"].items():
        L.append(f"| {v['caption']} | {v['data_mean']} ({v['n_data']}) | {v['data_hist']} | {v['model_mean']} ({v['n_model']}) | {v['model_hist']} |")
    L += ["", "## E2  Exact-count rate vs guidance scale w (n per cell = %d)" % a.n, "", "| caption | " + " | ".join(f"w={w}" for w in (1.0, 2.0, 3.0, 5.0, 7.5, 10.0)) + " |", "|---|" + "---|" * 6]
    for noun in ("pipe", "enemy"):
        for n in (1, 2, 3, 4):
            cells = [res["E2"][f"{noun} n={n} w={w}"] for w in (1.0, 2.0, 3.0, 5.0, 7.5, 10.0)]
            L.append(f"| {cells[0]['caption']} | " + " | ".join(f"{c['exact']:.0%} (mean {c['mean']})" for c in cells) + " |")
    L += ["", "## E3  Structure: generated vs real windows", "", "```", json.dumps(res["E3"], indent=1), "```"]
    (out / "RCA_TABLES.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
