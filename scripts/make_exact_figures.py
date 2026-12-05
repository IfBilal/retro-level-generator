"""Figures and numbers for the exact-count / exact-place layer: python scripts/make_exact_figures.py

Explain-me:
  What: reads the saved measurements (raw-model experiments, the exact-count grid, the random-specification stress runs, the real-web-app accuracy
        report) and writes one summary JSON plus three figures.  Nothing is typed by hand: every number in the report section comes from here.
  In/Out: reports/exact_count_eval/**, reports/accuracy_report/results.csv -> reports/exact_count_eval/SUMMARY.json, report/figures/fig17..fig19.
  Previous: eval_exact_counts.py, rca_model.py, eval_random_specs.py, build_accuracy_report.py.  Next: build_report.py.   Try: change DPI below.
"""
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
EX = ROOT / "reports/exact_count_eval"
FIG = ROOT / "report/figures"
DPI = 150
WS = (1.0, 2.0, 3.0, 5.0, 7.5, 10.0)
RUNS = {"rand80": "random run A (coins, enemies, cannons)", "rand100": "random run B", "rand_qb3": "random run C (+ question blocks)", "rand_post": "random run D (after later fixes)"}


def stress(label):
    rows = [json.loads(x) for x in (EX / label / "rows.jsonl").read_text().splitlines() if x.strip()]
    judged = [r for r in rows if "refused" not in r]
    return {"n": len(judged), "exact": sum(bool(r["ok_player"]) for r in judged), "met_but_wrong": sum(r.get("app_says") == "met" and not r["ok_player"] for r in judged)}


def failure_sheet():
    """fig20: the saved one-shot failure gallery (4 x 5 cells, 128 px picture under an 18 px title whose long prompts overprint) cut into its pictures,
    enlarged and numbered.  Reads only the saved image; the test set is not touched."""
    from PIL import Image, ImageDraw
    src = Image.open(ROOT / "reports/final/failure_gallery.png").convert("RGB")
    cw, ch = src.width // 4, src.height // 5
    out = Image.new("RGB", (5 * 264, 4 * 278), "white")
    d = ImageDraw.Draw(out)
    for i in range(20):
        x, y = (i % 4) * cw, (i // 4) * ch
        pic = src.crop((x, y + ch - 128, x + 128, y + ch)).resize((256, 256), Image.NEAREST)
        ox, oy = (i % 5) * 264, (i // 5) * 278
        out.paste(pic, (ox, oy + 18))
        d.text((ox + 2, oy + 4), f"#{i + 1}", fill="black")
    out.save(FIG / "fig20_failures.png")


def main():
    rca = json.loads((EX / "rca/rca.json").read_text())
    probe = json.loads((EX / "rca/E4_probe.json").read_text())
    grid = json.loads((EX / "final_counts/summary.json").read_text())
    acc = list(csv.DictReader(open(ROOT / "reports/accuracy_report/results.csv")))
    out = {"stress": {k: stress(k) for k in RUNS if (EX / k / "rows.jsonl").exists()},
           "web": {g: {"n": sum(r["group"] == g for r in acc), "ok": sum(r["group"] == g and r["result"] == "PASS" for r in acc)} for g in ("teacher", "random")},
           "web_total": {"n": len(acc), "ok": sum(r["result"] == "PASS" for r in acc)},
           "probe_min": min(v["probe_accuracy_unseen_captions"] for v in probe.values() if isinstance(v, dict) and "probe_accuracy_unseen_captions" in v),
           "e3": rca["E3"]}
    pick = {e["label"] + "|" + e["exp"]: e for e in grid}
    out["grid"] = {k: {"rate": v["all_exact"]["rate"], "hits": v["all_exact"]["hits"], "n": v["n"], "median_s": v["median_seconds"]} for k, v in pick.items()}
    FIG.mkdir(parents=True, exist_ok=True)

    # fig17: raw model, exact count vs guidance
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
    for a, noun in zip(ax, ("pipe", "enemy")):
        for n in (1, 2, 3, 4):
            a.plot(WS, [rca["E2"][f"{noun} n={n} w={w}"]["exact"] for w in WS], marker="o", label=f"asked {n}")
        a.axvline(7.5, color="grey", ls=":", lw=1)
        a.set_title(f"raw model, one window: exact {noun} count")
        a.set_xlabel("guidance w (dotted: the frozen 7.5)")
        a.set_ylim(0, 1)
    ax[0].set_ylabel("share of draws with exactly that count")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "fig17_raw_counting.png", dpi=DPI)
    plt.close(fig)

    # fig18: raw model vs the whole app, same request
    raw = pick["4 pipes + 3 enemies|raw16"]
    raw80 = pick["4 pipes + 3 enemies|raw80"]
    app80 = pick["4 pipes + 3 enemies (digits)|app80"]
    app112 = pick["4 pipes + 3 enemies (digits)|app112"]
    vals = [raw["all_exact"]["rate"], raw80["all_exact"]["rate"], app80["all_exact"]["rate"], app112["all_exact"]["rate"]]
    names = ["raw model\n16 columns", "raw model\n80 columns", "app (planner + check)\n80 columns", "app (planner + check)\n112 columns"]
    fig, ax = plt.subplots(figsize=(8, 3.2))
    ax.bar(names, vals, color=["#cc6677", "#cc6677", "#117733", "#117733"])
    for i, v in enumerate(vals):
        ax.text(i, v + 0.02, f"{v:.0%}", ha="center", fontsize=10)
    ax.set_ylim(0, 1.15)
    ax.set_title("'4 pipes + 3 enemies': share of levels with exactly that")
    fig.tight_layout()
    fig.savefig(FIG / "fig18_raw_vs_app.png", dpi=DPI)
    plt.close(fig)

    # fig19: how exact counts and places are produced
    steps = ["sentence", "parser: exact counts\n+ ordered parts", "planner: what each\n16-column window\nmust ADD",
             "model draws many\ncandidate windows", "keep the exact one\n(else redraw)", "verifier counts the\nraw AND shown tiles", "page: 'match'\nor what is unmet"]
    fig, ax = plt.subplots(figsize=(11, 1.9))
    ax.axis("off")
    for i, t in enumerate(steps):
        x = i * 1.45
        ax.add_patch(FancyBboxPatch((x, 0), 1.2, 1.0, boxstyle="round,pad=0.04", fc="#e8eef8" if i != 3 else "#fde9c8", ec="#335"))
        ax.text(x + 0.6, 0.5, t, ha="center", va="center", fontsize=8.5)
        if i < len(steps) - 1:
            ax.annotate("", xy=(x + 1.45, 0.5), xytext=(x + 1.24, 0.5), arrowprops=dict(arrowstyle="->"))
    ax.set_xlim(-0.1, len(steps) * 1.45)
    ax.set_ylim(-0.15, 1.15)
    fig.tight_layout()
    fig.savefig(FIG / "fig19_exact_layer.png", dpi=DPI)
    plt.close(fig)
    failure_sheet()
    (EX / "SUMMARY.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: out[k] for k in ("stress", "web", "web_total", "probe_min")}, indent=1))


if __name__ == "__main__":
    sys.exit(main())
