"""Regenerate every report figure from saved artifacts:  python scripts/make_figures.py  -> report/figures/*.png

Explain-me:
  What: draws the pipeline diagram, training curves, the G-P3 broken-vs-copy trade-off curves, the checker calibration and
        physics-contract plots, the CFG sweep and copies the key sample sheets.  Missing inputs are skipped with a note, so the
        script can be run at any stage.  Nothing is hand-made (CLAUDE.md §3).
  In/Out: runs/*/metrics.csv, reports/gates/*/RESULT.json, reports/dev_eval, reports/final -> report/figures/.
  Try: delete report/figures and re-run: every file comes back identical (figures are deterministic).
"""
import csv
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "report" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

done, skipped = [], []


def note(name, ok):
    (done if ok else skipped).append(name)


def read_csv(p):
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


def smooth(y, k=10):
    out, acc = [], []
    for v in y:
        acc.append(v)
        acc = acc[-k:]
        out.append(sum(acc) / len(acc))
    return out


def fig_pipeline():
    steps = ["Typed sentence", "Prompt normalizer\n(rules + lexicon)", "Scene captions\n+ count plan", "MiniLM (frozen)\n+ adapter", "U-Net denoiser\n18.3 M, CFG, DDIM",
             "Sliding windows\n16x16, stride 8", "Verify counts,\nframe, sanitize", "Playability\nchecker (A*)", "Playable game\n(Phaser, offline)"]
    pos = [(0, 1), (1, 1), (2, 1), (3, 1), (4, 1), (4, 0), (3, 0), (2, 0), (1, 0)]            # two rows, read as a U-turn, so the labels stay legible on a page
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.axis("off")
    for i, (t, (cx, cy)) in enumerate(zip(steps, pos)):
        x, y = cx * 2.2, cy * 1.7
        ax.add_patch(FancyBboxPatch((x, y), 1.7, 0.9, boxstyle="round,pad=0.05", fc="#ffe3b3" if i in (4, 7) else "#dbe9ff", ec="#335"))
        ax.text(x + 0.85, y + 0.45, t, ha="center", va="center", fontsize=9.5)
        if i < len(steps) - 1:
            nx, ny = pos[i + 1][0] * 2.2, pos[i + 1][1] * 1.7
            if ny == y:
                d = 1 if nx > x else -1
                ax.annotate("", xy=(nx - 0.07 if d > 0 else nx + 1.77, y + 0.45), xytext=(x + 1.77 if d > 0 else x - 0.07, y + 0.45), arrowprops={"arrowstyle": "->"})
            else:
                ax.annotate("", xy=(x + 0.85, ny + 0.97), xytext=(x + 0.85, y - 0.07), arrowprops={"arrowstyle": "->"})
    ax.text(0.0, -0.45, "failed check: re-sample the window where the count or the route failed (hard budgets)", fontsize=9)
    ax.set_xlim(-0.2, 10.8)
    ax.set_ylim(-0.7, 2.8)
    fig.savefig(FIG / "fig01_pipeline.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    note("fig01_pipeline", True)


def fig_training_curves():
    runs = [("U-lin", "uncond linear"), ("U-cos", "uncond cosine"), ("U-lin-d", "uncond linear (dense run)"), ("U-cos-d", "uncond cosine (dense run)"),
            ("U-lin-ad", "linear + aux CE"), ("C-main", "conditional (cosine)")]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    any_ = False
    for r, lab in runs:
        p = ROOT / "runs" / r / "metrics.csv"
        if p.exists():
            rows = read_csv(p)
            ax.plot([int(x["step"]) for x in rows], smooth([float(x["loss"]) for x in rows]), label=lab, lw=1.2)
            any_ = True
    ax.set_yscale("log"); ax.set_xlabel("step"); ax.set_ylabel("training loss (smoothed)"); ax.legend(fontsize=7); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(FIG / "fig02_training_loss.png", dpi=150); plt.close(fig)
    note("fig02_training_loss", any_)


def fig_p3_tradeoff():
    sources = [("P3_lin_dense", "linear, MSE"), ("P3_cos_dense", "cosine, MSE"), ("P3_lin_auxdense", "linear, aux CE 0.001")]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    any_ = False
    for d, lab in sources:
        p = ROOT / "reports/gates" / d / "RESULT.json"
        if not p.exists():
            continue
        rows = sorted(json.loads(p.read_text())["diagnostics"]["all_checkpoint_rows"], key=lambda r: r["step"])
        ax[0].plot([r["step"] for r in rows], [r["broken_rate"] for r in rows], "o-", label=lab)
        ax[1].plot([r["step"] for r in rows], [r["copy_rate"] for r in rows], "o-", label=lab)
        any_ = True
    ax[0].axhline(0.05, ls="--", c="k"); ax[0].set_title("broken-structure rate (gate <= 0.05)")
    ax[1].axhline(0.1543, ls="--", c="k"); ax[1].set_title("copy rate (gate <= 0.154)")
    for a in ax:
        a.set_xlabel("step"); a.grid(alpha=.3); a.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(FIG / "fig03_p3_tradeoff.png", dpi=150); plt.close(fig)
    note("fig03_p3_tradeoff", any_)


def fig_val_buckets():
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    any_ = False
    for run, sched in (("U-lin", "linear"), ("U-cos", "cosine")):
        p = ROOT / "runs" / run / "step_0015000.val.json"
        if p.exists():
            v = json.loads(p.read_text())
            b = v.get("buckets") or v.get("val_loss_per_bucket") or v
            vals = [x["val_loss"] if isinstance(x, dict) else x for x in (b if isinstance(b, list) else list(b.values()))][:10]
            ax.plot(range(10), vals, "o-", label=f"{sched} dev loss")
            any_ = True
    ax.set_yscale("log"); ax.set_xlabel("noise bucket (t/100)"); ax.set_ylabel("eps-MSE"); ax.legend(); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(FIG / "fig04_val_buckets.png", dpi=150); plt.close(fig)
    note("fig04_val_buckets", any_)


def fig_checker():
    cal = ROOT / "reports/gates/P5b/calibration.json"
    rep = ROOT / "reports/gates/P5b/game_replay.json"
    if not cal.exists():
        note("fig05_checker", False)
        return
    c = json.loads(cal.read_text())
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    ax[0].bar(["full levels\n(36)", "framed windows\n(432)"], [c["full_level_solved_rate"], c["windows"]["solved_rate"]], color=["#4477aa", "#66ccee"])
    ax[0].axhline(0.9, ls="--", c="k"); ax[0].set_ylim(0, 1); ax[0].set_title("checker: share of REAL train/dev solved (target 0.90)")
    if rep.exists():
        r = json.loads(rep.read_text())["rows"]
        names = [x["case"] for x in r]
        ax[1].bar(range(len(r)), [1 if x["checker"] == "solved" else 0 for x in r], color="#ee6677", alpha=.6, label="checker solved")
        ax[1].plot(range(len(r)), [1 if (x.get("single_clean_jump") or x.get("replay_of_checker_path")) else 0 for x in r], "ko", ms=4, label="game engine clears")
        ax[1].set_xticks(range(len(r))); ax[1].set_xticklabels(names, rotation=90, fontsize=6); ax[1].legend(fontsize=7)
        ax[1].set_title("physics contract: checker vs the real engine")
    fig.tight_layout(); fig.savefig(FIG / "fig05_checker.png", dpi=150); plt.close(fig)
    note("fig05_checker", True)


def fig_cfg():
    p = ROOT / "reports/gates/P4/cfg_sweep.csv"
    if not p.exists():
        note("fig06_cfg", False)
        return
    rows = read_csv(p)
    fig, ax = plt.subplots(1, 3, figsize=(11, 3))
    w = [float(r["w"]) for r in rows]
    for a, k, t in zip(ax, ("c_score", "broken_rate", "copy_rate"), ("C-score vs w (gate >= 0.75)", "broken rate vs w", "copy rate vs w")):
        a.plot(w, [float(r[k]) for r in rows], "o-"); a.set_title(t); a.set_xlabel("CFG w"); a.grid(alpha=.3)
    ax[0].axhline(0.75, ls="--", c="k")
    fig.tight_layout(); fig.savefig(FIG / "fig06_cfg.png", dpi=150); plt.close(fig)
    note("fig06_cfg", True)


def fig_adherence():
    b = ROOT / "reports/audit/baseline_full/results.json"
    f = ROOT / "reports/audit/final/results.json"
    if not (b.exists() and f.exists()):
        note("fig16_adherence", False)
        return
    b, f = json.loads(b.read_text()), json.loads(f.read_text())
    cats = [c for c in sorted(b["by_category"]) if c in f["by_category"] and c != "adversarial"]
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    xs = range(len(cats))
    ax.bar([x - 0.2 for x in xs], [b["by_category"][c]["rate"] for c in cats], 0.4, label="before the fix (unmodified app)", color="#cc6677")
    ax.bar([x + 0.2 for x in xs], [f["by_category"][c]["rate"] for c in cats], 0.4, label="after the fix", color="#44aa99")
    for x, c in zip(xs, cats):
        lo, hi = f["by_category"][c]["ci95"]
        ax.plot([x + 0.2, x + 0.2], [lo, hi], c="k", lw=1)
    ax.axhline(0.9, ls="--", c="k", lw=0.8)
    ax.set_xticks(list(xs))
    ax.set_xticklabels([c.replace("_", "\n") for c in cats], fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("share of levels matching the prompt", fontsize=8)
    ax.set_title("Prompt adherence of generated levels (raw tiles, 10 seeds per prompt, 95% Wilson interval; dashed = 0.9 target)", fontsize=8)
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=False)
    ax.grid(alpha=.3, axis="y")
    fig.tight_layout()
    fig.savefig(FIG / "fig16_adherence.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    note("fig16_adherence", True)


def copy_sheets():
    for src, dst in (("reports/gates/P3_cos_dense/sample_sheet_cosine.png", "fig07_uncond_samples.png"),
                     ("reports/gates/P4/sample_sheet_best_w.png", "fig08_cond_samples.png"), ("reports/gates/P4/contrast.png", "fig09_contrast.png"),
                     ("reports/gates/P3_cos_dense/nearest_train_cosine.png", "fig10_nearest_train.png"), ("reports/assets/tile_contact_sheet.png", "fig11_tiles.png")):
        p = ROOT / src
        if p.exists():
            shutil.copy(p, FIG / dst)
        note(dst, p.exists())
    for i, dst in ((1, "fig13_showcase_stairs.png"), (5, "fig14_showcase_platforms.png"), (7, "fig15_showcase_coins.png")):
        sp = ROOT / "app/showcase" / f"showcase_{i:02d}.png"
        if sp.exists():
            shutil.copy(sp, FIG / dst)
        note(dst, sp.exists())
    for p in sorted((ROOT / "reports/gates/P5").glob("render_*.png"))[:4]:
        shutil.copy(p, FIG / f"fig12_{p.stem}.png")
        note(p.stem, True)


if __name__ == "__main__":
    for f in (fig_pipeline, fig_training_curves, fig_p3_tradeoff, fig_val_buckets, fig_checker, fig_cfg, fig_adherence, copy_sheets):
        try:
            f()
        except Exception as e:
            skipped.append(f"{f.__name__}: {e}")
    print("figures written:", ", ".join(done))
    if skipped:
        print("skipped:", "; ".join(skipped), file=sys.stderr)
