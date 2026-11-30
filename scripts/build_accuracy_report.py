"""Build the accuracy report (PDF + CSV) from a real-web-app stress run.

Explain-me:
  What: reads the per-case records saved while the REAL Streamlit page was driven in Chrome (each record has the prompt, what it asks for, what the
        drawn game contains, the level picture exactly as the page shows it, and a game start-screen snapshot) and lays them out one case per page:
        prompt, plain-English list of what was asked, an asked-vs-found table per place, and the level picture annotated with the pipe numbers and
        what stands in every gap, so a person can verify by eye.  Page 1 is the summary.
  In/Out: <records dir> (ui_out/*.json + *_png.png + *_game.png) -> <out dir>/ACCURACY_REPORT.pdf and results.csv.
  Try:  python scripts/build_accuracy_report.py --records /tmp/claude-1000/ui_out --out reports/accuracy_report
"""
import argparse
import csv
import json
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

KINDS = ["enemy", "coin", "cannon", "question block"]
NAMES = {"enemy": "enemies", "coin": "coins", "cannon": "cannons", "question block": "question blocks", "pipe": "pipes"}
GREEN, RED, GREY = "#1a7f37", "#cf222e", "#555555"


def place_label(i, n):
    if i == 0:
        return "before pipe 1"
    if i == n:
        return "after the last pipe"
    return f"between pipe {i} and pipe {i + 1}"


def wanted_vectors(rec):
    """Asked vectors per kind from the case spec stored in the record's 'asks' (parsed from the spec fields saved by the page driver)."""
    return rec.get("spec_slots")


def load(records: Path, cases_file: Path):
    cases = {c["id"]: c for c in json.load(open(cases_file))}
    recs = []
    for f in sorted(records.glob("*.json")):
        d = json.load(open(f))
        if d.get("id") not in cases:
            continue
        c = cases[d["id"]]
        d["case"] = c
        d["png_path"] = records / f"{d['id']}_png.png"
        d["game_path"] = records / f"{d['id']}_game.png"
        recs.append(d)
    return recs


def table_rows(rec):
    c, found = rec["case"], rec.get("found")
    rows = []
    if not found:
        return rows
    if "slots" in c:
        n = c["pipes"]
        rows.append(("pipes", str(n), str(found["pipes"]), n == found["pipes"]))
        for k in KINDS:
            want = c["slots"].get(k) or [0] * (n + 1)
            got = found[k]
            for i in range(max(len(want), len(got))):
                w, g = (want[i] if i < len(want) else 0), (got[i] if i < len(got) else 0)
                if w or g:
                    rows.append((f"{NAMES[k]} {place_label(i, n)}", str(w), str(g), w == g))
            if not any(want) and not any(got):
                pass
        quiet = [NAMES[k] for k in KINDS if not any(c["slots"].get(k) or []) and not any(found[k])]
        if quiet:
            rows.append(("nothing else (" + ", ".join(quiet) + ")", "0", "0", True))
    elif "counts" in c:
        for k in ["pipe"] + KINDS:
            w = c["counts"].get(k, 0)
            g = found["totals"].get(k, 0)
            if w or g:
                rows.append((f"total {NAMES[k]}", str(w), str(g), w == g))
        if not c["counts"]:
            rows.append(("total objects", "0", str(sum(found["totals"].values())), sum(found["totals"].values()) == 0))
        if "gaps" in c:
            rows.append(("floor gaps", str(c["gaps"]), str(found.get("gaps", "?")), c["gaps"] == found.get("gaps")))
        if "order" in c:
            rows.append(("left-to-right order", " -> ".join(c["order"]), "see picture", rec["ok"]))
    elif "ranges" in c:
        for k, (a, b) in c["ranges"].items():
            g = found["totals"].get(k, 0)
            rows.append((f"total {NAMES[k]}", f"{a} to {b}", str(g), a <= g <= b))
    return rows


def case_page(pdf, rec, idx, total):
    c = rec["case"]
    fig = plt.figure(figsize=(11.69, 8.27))
    ok = rec["ok"]
    refuse = "refuse" in c
    verdict = ("PASS" if ok else "FAIL") + (" (refused / flagged as required)" if refuse and ok else "")
    fig.text(0.04, 0.955, f"{c['id']}   case {idx}/{total}   [{c['group']}]", fontsize=9, color=GREY)
    fig.text(0.96, 0.955, verdict, fontsize=15, fontweight="bold", color=GREEN if ok else RED, ha="right")
    fig.text(0.04, 0.915, "PROMPT TYPED INTO THE APP:", fontsize=9, color=GREY)
    fig.text(0.04, 0.89, "\n".join(textwrap.wrap(f"“{c['text']}”", 120)) or "(empty)", fontsize=12, fontweight="bold", va="top")
    y = 0.80
    fig.text(0.04, y, "WHAT THE PROMPT ASKS FOR:", fontsize=9, color=GREY)
    fig.text(0.04, y - 0.02, "\n".join("• " + a for a in c.get("asks", [])[:9]), fontsize=9.5, va="top")
    rows = table_rows(rec)
    if rows:
        ax = fig.add_axes([0.50, 0.50, 0.46, 0.34])
        ax.axis("off")
        shown = rows[:12]
        cell = [[r[0][:46], r[1], r[2], "OK" if r[3] else "WRONG"] for r in shown]
        t = ax.table(cellText=cell, colLabels=["place / kind", "asked", "found in app", ""], loc="upper left", colWidths=[0.58, 0.12, 0.17, 0.13])
        t.auto_set_font_size(False)
        t.set_fontsize(8)
        t.scale(1, 1.15)
        for (r, col), cellobj in t.get_celld().items():
            if r > 0 and col == 3:
                cellobj.set_text_props(color=GREEN if cell[r - 1][3] == "OK" else RED, fontweight="bold")
        if len(rows) > 12:
            fig.text(0.50, 0.49, f"... and {len(rows) - 12} more rows (all OK)" if all(r[3] for r in rows[12:]) else f"... and {len(rows) - 12} more rows", fontsize=8, color=GREY)
    else:
        why = rec.get("alerts", "")[:300] or "; ".join(rec.get("bad", []))
        fig.text(0.50, 0.80, "What the app said:", fontsize=9, color=GREY)
        fig.text(0.50, 0.78, "\n".join(textwrap.wrap(why, 80)), fontsize=9, va="top")
    # level picture exactly as the app shows it, annotated
    if rec["png_path"].exists():
        img = np.asarray(Image.open(rec["png_path"]).convert("RGB"))                # the page serves the picture as JPEG: read by content, not by the file extension
        ax = fig.add_axes([0.04, 0.10, 0.92, 0.30])
        ax.imshow(img, aspect="auto")
        ax.set_xticks([])
        ax.set_yticks([])
        found = rec.get("found")
        if found:
            W = img.shape[1]
            C = found["C"]
            n = found["pipes"]
            px = lambda col: col / C * W  # noqa: E731
            pipes = found["cols"]["pipe"]
            for k, p in enumerate(pipes):
                ax.axvline(px(p + 1), color="#cf222e", lw=0.8, ls="--", alpha=0.7)
                ax.text(px(p + 1), 0.04, f"pipe {k + 1}", color="#cf222e", fontsize=7, ha="center", va="bottom", transform=ax.get_xaxis_transform(),
                        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="#cf222e", lw=0.5, alpha=0.9))
            edges = [0] + [px(p + 1) for p in pipes] + [W]
            for i in range(n + 1):
                parts = []
                for k in KINDS:
                    v = found[k][i] if i < len(found[k]) else 0
                    if v:
                        parts.append(f"{v} {k if k != 'question block' else 'q-block'}")
                if parts:
                    ax.text((edges[i] + edges[i + 1]) / 2, 1.02, "\n".join(parts), color="#0b5cad", fontsize=7, ha="center", va="bottom", transform=ax.get_xaxis_transform(), fontweight="bold")
        fig.text(0.04, 0.415, "LEVEL AS SHOWN IN THE APP (Picture tab) - red dashed = pipes, blue = what the app's level holds in each gap:", fontsize=8, color=GREY)
    if rec["game_path"].exists():
        g = np.asarray(Image.open(rec["game_path"]).convert("RGB"))
        axg = fig.add_axes([0.04, 0.012, 0.145, 0.075])
        axg.imshow(g)
        axg.set_xticks([])
        axg.set_yticks([])
        fig.text(0.195, 0.05, "game start screen (the playable view)", fontsize=7, color=GREY)
    foot = rec.get("foot", "")
    fig.text(0.96, 0.02, f"app footer: {foot[:70]}", fontsize=7, color=GREY, ha="right")
    app_msg = rec.get("alerts", "")
    if app_msg:
        fig.text(0.04, 0.095, "app message: " + textwrap.shorten(app_msg.replace("\n", " "), 190), fontsize=6.5, color=GREY, va="top")
    pdf.savefig(fig)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", default="/tmp/claude-1000/ui_out")
    ap.add_argument("--cases", default="/tmp/claude-1000/final_cases.json")
    ap.add_argument("--out", default="reports/accuracy_report")
    ap.add_argument("--title", default="text2mario - accuracy report from the real web app")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    recs = load(Path(a.records), Path(a.cases))
    recs.sort(key=lambda r: r["id"])
    n = len(recs)
    ok = sum(bool(r["ok"]) for r in recs)
    groups = {}
    for r in recs:
        g = groups.setdefault(r["case"]["group"], [0, 0])
        g[1] += 1
        g[0] += bool(r["ok"])
    with open(out / "results.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "group", "prompt", "result", "problems", "app_footer"])
        for r in recs:
            w.writerow([r["id"], r["case"]["group"], r["case"]["text"], "PASS" if r["ok"] else "FAIL", "; ".join(r.get("bad", [])), r.get("foot", "")])
    with PdfPages(out / "ACCURACY_REPORT.pdf") as pdf:
        fig = plt.figure(figsize=(11.69, 8.27))
        fig.text(0.05, 0.93, a.title, fontsize=18, fontweight="bold")
        fig.text(0.05, 0.89, "Every case below was typed into the real Streamlit page, the page generated the level, and the level was then read back from the page.", fontsize=10)
        fig.text(0.05, 0.84, f"RESULT: {ok} of {n} cases correct", fontsize=22, fontweight="bold", color=GREEN if ok == n else RED)
        y = 0.78
        for g, (k, m) in groups.items():
            fig.text(0.05, y, f"• {g}: {k} / {m} correct", fontsize=12)
            y -= 0.035
        notes = [
            "HOW TO VERIFY BY YOURSELF",
            "1. Each page shows the exact sentence typed into the app and a plain-English list of what it asks for (exact numbers, exact places).",
            "2. The picture is the level as the app's Picture tab shows it. Red dashed lines mark the pipes (numbered left to right); blue text lists what the app's",
            "   level holds in every gap (before pipe 1, between pipes, after the last pipe). Count the sprites yourself: coins, enemies, cannons, ? blocks.",
            "3. The table lists asked vs found for every place; OK/WRONG per row. 'Nothing else' rows confirm no unrequested objects appeared.",
            "4. 'found' comes from the game that the page actually draws (tile layer and sprites), not from the generator's own bookkeeping.",
            "",
            "WHAT 'CORRECT' MEANS",
            "Exact counts of every requested object, in the exact place asked, and no other objects. Questions blocks are drawn as ? blocks. Sentences that cannot",
            "be built exactly (marked 'refused / flagged') are correct only if the app says so on the page and does not silently build something different.",
            "",
            "HONEST LIMITS",
            "This is a sample of sentences, not every possible sentence. Dense sentences may need a wider level and take longer. 'Route found' (playable) is the",
            "checker's estimate, not a proof. Unsupported sentence shapes are refused with a rewrite hint rather than guessed.",
        ]
        y = 0.55
        for line in notes:
            fig.text(0.05, y, line, fontsize=9.5 if not line.isupper() else 10.5, fontweight="bold" if line.isupper() else "normal")
            y -= 0.03
        pdf.savefig(fig)
        plt.close(fig)
        # index pages
        per = 38
        for s in range(0, n, per):
            fig = plt.figure(figsize=(11.69, 8.27))
            fig.text(0.04, 0.95, f"Index ({s + 1}-{min(n, s + per)} of {n})", fontsize=13, fontweight="bold")
            ax = fig.add_axes([0.03, 0.03, 0.94, 0.89])
            ax.axis("off")
            cell = [[r["id"], textwrap.shorten(r["case"]["text"], 112), "PASS" if r["ok"] else "FAIL"] for r in recs[s:s + per]]
            t = ax.table(cellText=cell, colLabels=["id", "prompt", "result"], loc="upper left", colWidths=[0.07, 0.83, 0.07])
            t.auto_set_font_size(False)
            t.set_fontsize(7)
            t.scale(1, 1.05)
            for (r, col), cellobj in t.get_celld().items():
                if r > 0 and col == 2:
                    cellobj.set_text_props(color=GREEN if cell[r - 1][2] == "PASS" else RED, fontweight="bold")
            pdf.savefig(fig)
            plt.close(fig)
        for i, r in enumerate(recs, 1):
            case_page(pdf, r, i, n)
    print(f"{ok}/{n} correct -> {out / 'ACCURACY_REPORT.pdf'} ({n} cases)")


if __name__ == "__main__":
    main()
