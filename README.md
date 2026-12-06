# text2mario: type a sentence, play a verified level

**Live app (Streamlit Community Cloud): https://retro-level-generator-24i301524i3166-seb-aiproj.streamlit.app/**

Text-to-Mario-level diffusion project (Path A, Streamlit): a typed sentence becomes a full, framed, **checked** and **playable** level.
The decisions ledger and caption grammar are in `docs/docs/`. Code comments that cite a numbered "doc" refer to the group's planning notes; only the ledger (00) and the caption grammar (12) are part of the submission, and the report states every decision that matters.
Report: `report/report.pdf` · slides: `slides/slides.pdf` · evidence of evaluation: `evidence/` · model/data cards: [MODEL_CARD.md](MODEL_CARD.md), [DATA_CARD.md](DATA_CARD.md).

## What is here
| Part | Where |
|---|---|
| Data audit, level-grouped locked split, caption detector (7,687/7,687 captions), dataset | `src/text2mario/data`, `captions`, `scripts/audit_dataset.py`, `data/splits/` |
| Diffusion maths, U-Net (18.3 M), EMA, trainer, text conditioner, CFG sampler | `src/text2mario/diffusion`, `models`, `train`, `text` |
| Prompt normalizer (free text -> canonical captions) | `src/text2mario/text/normalizer.py` |
| Full-level generation (outpainting, framing, sanitizer, verify loop) | `src/text2mario/generate/` |
| Playability checker (A*, simulated jumps) + reference-solver bridge | `src/text2mario/playability/`, `scripts/derive_physics.py` |
| Browser game (Phaser, one offline HTML file) and level schema/exports | `app/static/game/`, `src/text2mario/render/` |
| Streamlit app (Studio, Gallery, About) | `app/streamlit_app.py`, `src/text2mario/app/service.py` |
| Evaluation (C-score, structure metrics, seams, level-clustered CIs), gates, freeze, one-shot test | `src/text2mario/eval/`, `scripts/gate_p*.py`, `freeze.py`, `eval_test.py` |
| Tests (fast suite + headless-browser end-to-end) | `tests/` |

## Run the app
With plain `pip` (Python 3.12): `python -m venv .venv && source .venv/bin/activate`, then `pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu` (or, on an NVIDIA laptop, `pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126`), then `pip install -r requirements.txt`, then `PYTHONPATH=src streamlit run app/streamlit_app.py`. The same with `uv`:
```bash
uv venv --python 3.12 .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
uv pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu    # or the CUDA wheel of the same minor
uv pip install -r requirements-dev.txt                                            # GPU laptop actually used for the demo: torch 2.14.1+cu126, streamlit 1.67.0
streamlit run app/streamlit_app.py --server.address 127.0.0.1   # (or scripts/run_app.sh) uses the exported bundle in app/model/ (or set T2M_CKPT=path/to/step_XXXX.pt)
```
Without a GPU the app switches to CPU fast mode automatically. The exported bundle in `app/model/` already contains the (fp16) MiniLM encoder, so the app needs no download and runs offline.

One command for the live demo (preflight, warm-up, app): `scripts/demo_local.sh` (guide: [docs/DEMO_LOCAL.md](docs/DEMO_LOCAL.md)).

## Using the app (user guide)
1. Type a sentence, or click an example. Exact numbers and places work: `4 pipes, 3 coins between the first and second pipe, 2 enemies after the last pipe`.
2. Press **Generate & Play**. A green message confirms what was matched on the tiles; anything unmet or not understood is listed.
3. Click the game: arrows / WASD to move, Space to jump, Shift to run, R to restart. The tabs offer the picture, details and downloads.
4. **Only what I describe** (default on) keeps unmentioned objects out. Unsupported requests (themes such as castle or lava) are refused with a hint.

## Rebuild everything
```bash
python scripts/fetch_data.py && python scripts/build_index.py && python scripts/fetch_models.py && python scripts/fetch_assets.py && python scripts/make_atlas.py
python scripts/audit_dataset.py && python scripts/gate_p1.py && python scripts/gate_p2.py && python scripts/verify_env.py
pytest -q -m "not slow"                                   # fast suite;  pytest -q -m slow  = headless-browser end-to-end
PYTHONPATH=src python -m text2mario.train.train --config configs/cond_main.yaml --run-dir runs/C-main
python scripts/gate_p4.py --ckpt runs/C-main/step_XXXXXXX.pt && python scripts/gate_p5.py --ckpt runs/C-main/step_XXXXXXX.pt
python scripts/freeze.py --ckpt runs/C-main/step_XXXXXXX.pt --w 5 && python scripts/eval_test.py          # one shot
python scripts/export_cloud_ckpt.py runs/C-main/step_XXXXXXX.pt && python scripts/make_figures.py && python scripts/build_report.py
```
Deployed on Streamlit Community Cloud: https://retro-level-generator-24i301524i3166-seb-aiproj.streamlit.app/ (how: [DEPLOY.md](DEPLOY.md)).

## Prompt adherence (end-to-end audit)
The app is audited against what a sentence asks for: counts ("one pipe"), ordering ("X, then Y"), negation ("no pipes") and unsatisfiable input. Before the audit only 116/630 generated levels matched; now 630/630 (same prompts and seeds), 630/630 on pristine seeds and 100/100 on held-out prompts.
Counts are planned across the 16-column windows and verified on the raw level, never edited; what could not be met is said in the page. Report: [reports/audit/AUDIT_REPORT.md](reports/audit/AUDIT_REPORT.md); evidence index: [evidence/audit/INDEX.md](evidence/audit/INDEX.md); reproduce with `python scripts/audit_adherence.py --label try --seeds fresh`.

## Exact counts and places
Report section 6c; one page per tested sentence in [reports/accuracy_report/ACCURACY_REPORT.pdf](reports/accuracy_report/ACCURACY_REPORT.pdf); root-cause analysis in [reports/exact_count_eval/RCA.md](reports/exact_count_eval/RCA.md).

## Honest status
Several gates failed and are documented with their evidence and fallbacks, not hidden: G-P3 (unconditional baseline; waiver), G-P4 (P4.04), G-P5 (seam ratio),
G-P5b (checker vs reference solver; `S_noplay` used for selection), and the checker's real-level solve-rate target. G-P6, G-P7 and G-P8 pass. See the report (sections 5-8) and `reports/gates/*/RESULT.json`.

## Credits
Builds on the MarioDiffusion dataset and idea (Schrum et al., arXiv 2507.00184, MIT). Phaser 3 (MIT), Kenney Pixel Platformer (CC0), all-MiniLM-L6-v2 (Apache-2.0).
See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and [LICENSES/](LICENSES/) for what is external and what is our own work.
