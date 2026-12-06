"""Build report/report.pdf (and report.html) from report/report_template.md + saved result files.

Explain-me:
  What: every {{key}} in the template is filled from the JSON artifacts (gates, dev evals, final test metrics, checker calibration),
        so no number in the report is typed by hand.  Missing artifacts print as "n/a (not run)".  Markdown -> HTML (python-markdown)
        -> PDF through headless Chromium (Playwright).  Figures come from report/figures (scripts/make_figures.py).
  In/Out: report/report_template.md + reports/** -> report/report.md, report.html, report.pdf.
  Try: python scripts/build_report.py --no-pdf   (fast check of the placeholders)
"""
import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REP = ROOT / "report"


def J(p):
    p = ROOT / p
    return json.loads(p.read_text()) if p.exists() else None


def fmt(v, nd=3):
    if v is None:
        return "n/a (not run)"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


def ci(d, nd=3, clusters=None):
    """mean [95% CI].  With a single cluster (P-rand has no source levels) an interval is meaningless: show the point estimate only."""
    if not d:
        return "n/a (not run)"
    if clusters is not None and clusters <= 1:
        return f"{d['mean']:.{nd}f} (no level clusters, no interval)"
    return f"{d['mean']:.{nd}f} [{d['ci95'][0]:.{nd}f}, {d['ci95'][1]:.{nd}f}]"


NL = chr(10)


def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return NL.join(out)


def p3_table() -> str:
    rows = []
    for d, lab in (("P3_lin_dense", "linear, MSE"), ("P3_cos_dense", "cosine, MSE"), ("P3_lin_auxdense", "linear, aux CE 0.001"), ("P3_cos_aux", "cosine, aux CE 0.001")):
        r = J(f"reports/gates/{d}/RESULT.json")
        if not r:
            continue
        for x in sorted(r["diagnostics"]["all_checkpoint_rows"], key=lambda x: x["step"]):
            if x["step"] >= 8000:
                rows.append((lab, x["step"], f"{x['broken_rate']:.3f}", f"{x['copy_rate']:.3f}", f"{x['floor_valid']:.3f}", f"{x['novelty_med']:.1f}"))
    return md_table(["variant", "step", "broken rate (gate <= 0.05)", "copy rate (gate <= 0.154)", "floor validity", "median nearest-train Hamming"], rows) if rows else "n/a (not run)"


def cfg_table() -> str:
    p = ROOT / "reports/gates/P4/cfg_sweep.csv"
    if not p.exists():
        return "n/a (not run)"
    import csv
    rows = list(csv.DictReader(open(p)))
    return md_table(["w", "C-score", "exact match", "broken rate", "median novelty", "copy rate", "S_noplay"],
                    [(r["w"], r["c_score"], r["exact_match"], r["broken_rate"], r["novelty_med"], r["copy_rate"], r["S_noplay"]) for r in rows])


def x1_table() -> str:
    rows = []
    for tag, lab in (("C-main", "C-main (MSE)"), ("C-x01", "X1 (aux CE 0.001)")):
        for f in sorted((ROOT / "reports/dev_eval").glob(f"{tag}_*_p_dev_w5.json")):
            r = json.loads(f.read_text())
            rows.append((lab, r["step"], f"{r['c_score']:.3f}", f"{r['broken_rate']:.3f}", f"{r['novelty_med']:.1f}", f"{r['copy_rate']:.3f}"))
    return NL + NL + md_table(["run", "step", "C-score (w=5)", "broken rate", "median novelty", "copy rate"], sorted(rows, key=lambda r: (r[0], r[1]))) if rows else "n/a (not run)"


def baseline_table() -> str:
    b = J("reports/dev_eval/baselines.json")
    if not b:
        return "n/a (not run)"
    rows = []
    for k, v in b["baselines"].items():
        rows.append((k.replace("_", " "), f"{v['c_score']:.3f}", f"{v['exact_match']:.3f}", f"{v.get('broken_rate', float('nan')):.3f}" if "broken_rate" in v else "-",
                     f"{v['copy_rate']:.3f}" if "copy_rate" in v else "-", f"{v['novelty_med']:.1f}" if "novelty_med" in v else "-"))
    m = b.get("model_at_w_star") or {}
    if m:
        rows.append((f"**model (w* = {m['w']})**", f"{m['c_score']:.3f}", f"{m['exact_match']:.3f}", f"{m['broken_rate']:.3f}", f"{m['copy_rate']:.3f}", f"{m['novelty_med']:.1f}"))
    return md_table(["dev comparator", "C-score", "exact match", "broken rate", "copy rate", "median novelty"], rows)


def adherence_table() -> str:
    """Prompt adherence at the app level, baseline (unmodified pipeline) vs final audit round, per category (reports/audit/*/results.json)."""
    b, f = J("reports/audit/baseline_full/results.json"), J("reports/audit/final/results.json")
    if not b or not f:
        return "n/a (not run)"
    rows = []
    for c in sorted(set(b["by_category"]) | set(f["by_category"])):
        x, y = b["by_category"].get(c), f["by_category"].get(c)
        cell = lambda d: "-" if not d else f"{d['pass']}/{d['n']} = {d['rate']:.2f} [{d['ci95'][0]:.2f}, {d['ci95'][1]:.2f}]"
        rows.append((c.replace("_", " "), cell(x), cell(y)))
    rows.append(("**all levels**", f"{b['overall'][0]}/{b['overall'][1]} = {b['overall'][0] / b['overall'][1]:.2f}",
                 f"{f['overall'][0]}/{f['overall'][1]} = {f['overall'][0] / f['overall'][1]:.2f}"))
    return md_table(["category (10 seeds per prompt)", "baseline (before the fix)", "final round (after the fix)"], rows)


def per_level_table() -> str:
    p = ROOT / "reports/final/per_level_P-test.csv"
    if not p.exists():
        return ""
    import csv
    rows = list(csv.DictReader(open(p)))
    return "**Per held-out level (P-test)**" + NL + NL + md_table(["level", "samples", "C-score", "exact match", "broken rate", "floor validity"],
                                                     [(r["level"], r["n_samples"], r["c_score"], r["exact_match"], r["broken_rate"], r["floor_valid"]) for r in rows])


def plain_value(v):
    """A gate check value for the report: dicts such as {'pipes': 8, 'enemy_presence': 5} become 'pipes 8, enemy presence 5' (no raw Python in the text)."""
    if isinstance(v, dict):
        return ", ".join(f"{str(k).replace('_', ' ')} {plain_value(x)}" for k, x in v.items())
    return f"{v}"


def example_window() -> str:
    """One real training window drawn as text with its stored caption (first window of the train split that has a pipe, an enemy and a coin)."""
    try:
        import numpy as np
        import pandas as pd
        sys.path.insert(0, str(ROOT / "src"))
        from text2mario.data import tiles as T
        df = pd.read_parquet(ROOT / "data/processed/index.parquet")
        split = json.loads((ROOT / "data/splits/split_v1.json").read_text())["splits"]["train"]
        sc = np.load(ROOT / "data/processed/scenes_u8.npy")
        pick = df[df.level_id.isin(split) & df.caption.str.contains("pipe") & df.caption.str.contains("enem") & df.caption.str.contains("coin")].iloc[0]
        rows = ["".join(T.CHARS[int(v)] for v in r) for r in sc[int(pick.idx)]]
        return "```\n" + "\n".join(rows) + "\n```\nCaption: `" + str(pick.caption).strip() + "` (" + str(pick.level_name) + ", window " + str(int(pick.idx)) + ").\n"
    except Exception:  # noqa: BLE001 - data folder not present: say so instead of failing the build
        return "(example window not shown: data/processed is not present)\n"


def concept_table() -> str:
    p = ROOT / "reports/final/per_concept_P-test.csv"
    if not p.exists():
        return ""
    import csv
    rows = list(csv.DictReader(open(p)))
    return "**Per concept (P-test)**" + NL + NL + md_table(["concept", "support", "precision", "recall", "F1", "exact match", "bucket MAE"],
                                                  [({"enem": "enemy"}.get(r["concept"], r["concept"]), r["support"], r["precision"], r["recall"], r["f1"], r["exact_match"], r["bucket_mae"]) for r in rows])


def section() -> str:
    """The class section from report/team.yaml, "" when absent."""
    p = REP / "team.yaml"
    if not p.exists():
        return ""
    import yaml
    return str((yaml.safe_load(p.read_text(encoding="utf-8")) or {}).get("section", ""))


def team() -> list:
    """Members from report/team.yaml (kept out of git: names and roll numbers are personal data); [] when the file is absent."""
    p = REP / "team.yaml"
    if not p.exists():
        return []
    import yaml
    return (yaml.safe_load(p.read_text(encoding="utf-8")) or {}).get("members", [])


def exact_values(v: dict) -> None:
    """Numbers of the exact-count / exact-place section (scripts/make_exact_figures.py writes the summary)."""
    s = J("reports/exact_count_eval/SUMMARY.json")
    if not s:
        return
    names = {"rand80": "coins, enemies, cannons", "rand100": "coins, enemies, cannons (second set)", "rand_qb3": "with question blocks (same 100 sentences scored 98/100 before the last fix)",
             "rand_post": "fresh seed after all later changes"}
    v["stress_table"] = md_table(["random fully specific sentences", "exact", "app said 'match' but was wrong"],
                                 [(names[k], f"{r['exact']}/{r['n']}", r["met_but_wrong"]) for k, r in s["stress"].items()])
    v["web_total"] = f"{s['web_total']['ok']}/{s['web_total']['n']}"
    v["web_teacher"] = f"{s['web']['teacher']['ok']}/{s['web']['teacher']['n']}"
    v["web_random"] = f"{s['web']['random']['ok']}/{s['web']['random']['n']}"
    rr = J("reports/accuracy_report/rerun_service.json")
    v["rerun_line"] = ("**After the last code changes (6 Dec)** the same sentences were run again through the service call that the page uses (not through the browser): "
                       f"counts met on the raw level for {rr['summary']['met']}, refused with a message for {rr['summary']['refused']}, unmet for {rr['summary']['unmet']} of {rr['n']} "
                       "(`reports/accuracy_report/rerun_service.json`, `scripts/rerun_accuracy_service.py`). The page report itself was measured on 30 Nov, before those changes.") if rr else ""
    v["probe_min"] = f"{s['probe_min']:.0%}"
    g = s["grid"]
    v["raw16_both"] = f"{g['4 pipes + 3 enemies|raw16']['rate']:.0%}"
    v["raw80_both"] = f"{g['4 pipes + 3 enemies|raw80']['rate']:.0%}"
    for w in (80, 112):
        r = g[f"4 pipes + 3 enemies (digits)|app{w}"]
        v[f"app{w}_both"], v[f"app{w}_s"] = f"{r['hits']}/{r['n']}", f"{r['median_s']:.1f}"
    v["e3_orphan_gen"] = f"{s['e3']['generated_windows']['windows_with_orphan_halves']:.0%}"
    v["e3_orphan_real"] = f"{s['e3']['real_train_windows']['windows_with_orphan_halves']:.0%}"


def values() -> dict:
    v = {}
    exact_values(v)
    m_ = team()
    sec = f"Section {section()} &middot; " if section() else ""
    v["team_line"] = ("**" + sec + "Group (two members):** " + "; ".join(f"{x['name']} ({x['roll']})" for x in m_)) if m_ else ""
    v["team_html"] = ("<p class=big2>" + sec + " &nbsp;&middot;&nbsp; ".join(f"{x['name']} ({x['roll']})" for x in m_) + "</p>") if m_ else ""
    fz = J("FROZEN.json") or {}
    v["frozen_step"], v["frozen_w"], v["frozen_sha"] = fmt(fz.get("step")), fmt(fz.get("w")), (fz.get("checkpoint_sha256") or "n/a")[:16]
    v["frozen_schedule"] = fmt(fz.get("schedule"))
    m = J("reports/final/metrics.json") or {}
    for nm, key in (("P-test", "t"), ("P-rand", "r")):
        s = m.get(nm) or {}
        for k in ("c_score", "exact_match", "broken_rate", "floor_valid", "checker_verified_rate"):
            v[f"{key}_{k}"] = ci(s.get(k), 3, s.get("n_levels"))
        for k in ("novelty_med", "copy_rate", "tile_js", "rare_exact_match"):
            v[f"{key}_{k}"] = fmt(s.get(k))
        v[f"{key}_n_levels"] = fmt(s.get("n_levels"))
        v[f"{key}_n_prompts"] = fmt(s.get("n_prompts"))
        for k in ("null_other_level", "always_empty", "always_full_floor", "always_modal"):
            v[f"{key}_ref_{k}"] = ("undefined (no source levels)" if (s.get("references") or {}).get(k) != (s.get("references") or {}).get(k) else fmt((s.get("references") or {}).get(k)))
    c = m.get("P-casual-test") or {}
    v["casual_n1"], v["casual_c"] = fmt(c.get("N1_scene_count_acc")), fmt(c.get("c_score_generated_scenes_vs_expected"))
    v["casual_em"] = fmt(c.get("N4_exact_caption_match_vs_fullcorpus_table"))
    p4 = J("reports/gates/P4/RESULT.json") or {}
    d4 = p4.get("diagnostics", {})
    v["p4_pass"] = "PASS" if p4.get("pass") else ("FAIL" if p4 else "n/a (not run)")
    v["p4_w"] = fmt(d4.get("best_w"))
    v["p4_null"], v["p4_delta"] = fmt(d4.get("cscore_null_dev")), fmt(d4.get("delta_vs_null"))
    for ch in p4.get("checks", []):
        v[f"p4_{ch['id'].split('.')[1]}"] = plain_value(ch['value']) + (f" (95% CI {ch['ci95'][0]:.3f} to {ch['ci95'][1]:.3f})" if "ci95" in ch else "") + (" PASS" if ch["pass"] else " FAIL")
    a = d4.get("at_w_star", {})
    for k in ("c_score", "exact_match", "broken_rate", "floor_valid", "novelty_med", "copy_rate", "tile_js", "rare_exact_match"):
        v[f"dev_{k}"] = fmt(a.get(k))
    p5 = J("reports/gates/P5/RESULT.json") or {}
    d5 = p5.get("diagnostics", {})
    v["p5_pass"] = "PASS" if p5.get("pass") else ("FAIL / partial" if p5 else "n/a (not run)")
    for ch in p5.get("checks", []):
        v[f"p5_{ch['id'].split('.')[1]}"] = plain_value(ch['value']) + (f" (95% CI {ch['ci95'][0]:.3f} to {ch['ci95'][1]:.3f})" if "ci95" in ch else "") + (" PASS" if ch["pass"] else " FAIL")
    for k in ("verified_rate", "pre_repair_broken_rate", "seconds_per_level_mean", "seconds_per_level_p95", "real_dev_pseudo_seam_ratio_mean"):
        v[f"p5_{k}"] = fmt(d5.get(k))
    cal = J("reports/gates/P5b/calibration.json") or {}
    v["cal_levels"] = fmt(cal.get("full_level_solved_rate"))
    v["cal_windows"] = fmt((cal.get("windows") or {}).get("solved_rate"))
    p5b = J("reports/gates/P5b/RESULT.json") or {}
    mm = p5b.get("metrics", {})
    v["p5b_agree"], v["p5b_kappa"], v["p5b_fv"] = fmt(mm.get("agreement")), fmt(mm.get("kappa")), fmt(mm.get("false_verified_rate"))
    v["p5b_pass"] = "PASS" if p5b.get("pass") else ("FAIL" if p5b else "n/a (not run)")
    rv = J("reports/gates/P5b/replay_real_windows.json") or {}
    v["replay_rate"], v["replay_n"] = fmt(rv.get("replay_success_rate")), fmt(rv.get("n"))
    for tag in ("showcase", "p5"):
        rl = J(f"reports/gates/P5b/replay_levels_{tag}.json") or {}
        v[f"rl_{tag}_rate"] = fmt(round(rl["success_rate"] * rl["n"])) if rl.get("n") else "n/a (not run)"        # count, so the sentence reads "10 of 10"
        v[f"rl_{tag}_n"] = fmt(rl.get("n"))
    gr = J("reports/gates/P5b/game_replay.json") or {}
    v["game_unsound"] = fmt(len(gr.get("unsound_checker_solved_game_failed", [])) if gr else None)
    v["game_cases"] = fmt(gr.get("n"))
    p3 = J("reports/gates/P3_baseline_mse/RESULT.json") or {}
    v["p3_pass"] = "PASS" if p3.get("pass") else ("FAIL" if p3 else "n/a")
    lat = J("reports/app/latency.json") or {}
    for k, val in lat.items():
        v[f"lat_{k}"] = fmt(val, 1)
    x1 = J("reports/dev_eval/x01_summary.json") or {}
    for k, val in x1.items():
        v[f"x1_{k}"] = fmt(val)
    pytest = J("reports/testing/pytest_summary.json") or {}
    v["tests_total"], v["tests_pass"] = fmt(pytest.get("total")), fmt(pytest.get("passed"))
    v["tests_failed"] = fmt(pytest.get("failed"))
    v["tests_slow"] = "slow end-to-end suite: " + str(pytest.get("slow_suite", "not run")).split(" in ")[0]
    v["p3_table"], v["cfg_table"], v["x1_table"] = p3_table(), cfg_table(), x1_table()
    v["per_level_table"], v["concept_table"], v["baseline_table"] = per_level_table(), concept_table(), baseline_table()
    v["example_window"] = example_window()
    ref_nov = (J("reports/references/REFERENCES.json") or {}).get("novelty_ref_median_stride8", 13.0)
    for tag, key in (("C-main", "main"), ("C-x01", "x01")):
        r = J(f"reports/dev_eval/{tag}_0024000_p_dev_w5.json")
        if r:
            v[f"x1_c24_{key}"], v[f"x1_b24_{key}"], v[f"x1_cp24_{key}"] = fmt(r["c_score"]), fmt(r["broken_rate"]), fmt(r["copy_rate"])
            v[f"x1_S24_{key}"] = fmt(0.5 * r["c_score"] + 0.25 * (1 - r["broken_rate"]) + 0.25 * min(1.0, r["novelty_med"] / ref_nov))
    d = J("reports/gates/determinism.json") or {}
    b, f = J("reports/audit/baseline_full/results.json"), J("reports/audit/final/results.json")
    if b and f:
        v["adh_base_overall"] = f"{b['overall'][0]}/{b['overall'][1]}"
        v["adh_final_overall"] = f"{f['overall'][0]}/{f['overall'][1]}"
        v["adh_base_example"] = f"{b['by_category']['example']['pass']}/{b['by_category']['example']['n']}"
        v["adh_final_example"] = f"{f['by_category']['example']['pass']}/{f['by_category']['example']['n']}"
        v["adh_final_git"] = f["meta"]["git"]
        v["adh_final_device"] = f["meta"]["device"]
    v["adherence_table"] = adherence_table()
    v["det_same"], v["det_diff"], v["det_batch"] = fmt(d.get("same_seed_same_level")), fmt(d.get("different_seed_share_of_cells_changed")), fmt(d.get("window_alone_vs_in_batch_cells_equal"))
    return v


def render(md: str, vals: dict) -> str:
    missing = set()

    def sub(m):
        k = m.group(1)
        if k not in vals:
            missing.add(k)
            return "n/a (not run)"
        return str(vals[k])
    out = re.sub(r"\{\{([a-zA-Z0-9_]+)\}\}", sub, md)
    if missing:
        print("placeholders without a value:", ", ".join(sorted(missing)), file=sys.stderr)
    return out


CSS = """body{font-family:Georgia,serif;max-width:860px;margin:24px auto;padding:0 20px;line-height:1.45;font-size:11.5pt;color:#111}
h1,h2,h3{font-family:Arial,sans-serif;color:#1b2a49}h1{font-size:22pt}h2{font-size:15pt;border-bottom:1px solid #ccd;padding-bottom:3px;margin-top:26px}
table{border-collapse:collapse;margin:10px 0;font-size:9.5pt}td,th{border:1px solid #bbb;padding:3px 7px}th{background:#eef}
code,pre{font-family:Consolas,monospace;font-size:9.5pt;background:#f4f4f6}pre{padding:8px;white-space:pre-wrap;word-break:break-word}img{max-width:100%}
.figcap{font-size:9pt;color:#444;margin-top:-6px}"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-pdf", action="store_true")
    a = ap.parse_args()
    import markdown
    md = render((REP / "report_template.md").read_text(encoding="utf-8"), values())
    (REP / "report.md").write_text(md, encoding="utf-8")
    html = markdown.markdown(md, extensions=["tables", "fenced_code", "toc", "sane_lists"])
    page = f"<!doctype html><html><head><meta charset='utf-8'><title>text2mario report</title><style>{CSS}</style></head><body>{html}</body></html>"
    (REP / "report.html").write_text(page, encoding="utf-8")
    if a.no_pdf:
        print("wrote report.md / report.html")
        return
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        b = p.chromium.launch()
        pg = b.new_page()
        pg.goto((REP / "report.html").as_uri())
        pg.wait_for_timeout(500)
        pg.pdf(path=str(REP / "report.pdf"), format="A4", margin={"top": "18mm", "bottom": "18mm", "left": "16mm", "right": "16mm"},
               print_background=True)
        b.close()
    print("wrote report/report.pdf", (REP / "report.pdf").stat().st_size // 1024, "KB")


if __name__ == "__main__":
    main()
