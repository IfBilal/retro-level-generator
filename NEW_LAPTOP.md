# NEW_LAPTOP.md: continue the project on a different machine (RTX 4050 laptop, 16 GB RAM)

Written 2026-11-29 after the original GPU session was lost. Read this, then `CLAUDE.md`, then `HANDOFF.md`. Everything below says whether it was
**verified** (run on a CPU-only Linux box on 2026-11-29) or **not verified** (needs your GPU). Do not state a latency, memory or speed number as fact until you
measured it on this machine (CLAUDE.md rule 14).

## 0. What exists and what is gone

| | State |
|---|---|
| Code, configs, docs, tests, audit reports, gate evidence | on GitHub `main` |
| **Frozen model weights** | `app/model/t2m_ema.safetensors` (EMA of step 18,000, 73.6 MB) + `config.json` + fp16 MiniLM. sha256 in `app/model/EXPORT.json` |
| Full training checkpoint `runs/C-main/step_0018000.pt` (optimiser, RNG, sampler state) | **GONE** with the old machine (never published). Training cannot be *resumed*; `FROZEN.json` pins a file nobody can check any more (the bundle can be checked against `EXPORT.json`) |
| All other `runs/*` (C-x01, U-*, logs) | **GONE** |
| `data/raw`, `data/source`, `data/processed`, `models/minilm`, assets | git-ignored; **rebuilt by scripts** (section 1) |

So this laptop can: run the app, run every test and audit, measure real GPU speed, and **start new training from the bundle's weights (a fine-tune, step 0, new optimiser)** or train
variants from scratch. It cannot reproduce step 18,000 bit for bit.

## 1. Bootstrap (commands were run on a CPU box on 2026-11-29 unless marked)

```bash
git clone https://github.com/T361/retro-level-generator.git
cd retro-level-generator
uv venv --python 3.12 .venv && source .venv/bin/activate            # or: python3.12 -m venv .venv
nvidia-smi                                                          # NOT VERIFIED: driver must support the CUDA wheel you pick next
# torch: the same minor as the pins (2.15.0). PROGRESS.md records that on the old RTX 3060 Ti machine only the cu132 index had a 2.15.0 wheel
# (cu126/128/130 did not). Try cu132 first; if pip finds no matching wheel/driver, run `pip index versions torch --index-url <index>` and read the output.
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cu132        # NOT VERIFIED on the 4050
pip install -r requirements-dev.txt streamlit hypothesis                            # hypothesis is imported by 3 test files; requirements-dev.txt may not list it
export PYTHONPATH=src
python scripts/fetch_data.py          # VERIFIED: clones the two pinned repos, checks sha256 (needs network)
python scripts/build_index.py         # VERIFIED: 7,687 windows, 42 levels
python scripts/make_splits.py --check # VERIFIED: "identical to committed split_v1.json"
python scripts/fetch_models.py        # VERIFIED: MiniLM at the pinned revision into models/minilm
python scripts/fetch_assets.py && python scripts/make_atlas.py   # NOT VERIFIED (assets are normally committed; only needed if the game page lacks sprites)
git checkout data/MANIFEST.json       # fetch_data rewrites it with this OS's path separators; keep the committed copy
python scripts/verify_env.py --quick  # NOT VERIFIED on GPU. Expect machine profile laptop_4050 (auto-detected from the GPU name; or T2M_MACHINE=laptop_4050)
pytest -q -m "not slow"               # 1 test failed on a bare clone before step 2 above (needs data/processed); all passed after it except slow/GPU-only ones
pytest -q tests/test_cuda_graph.py    # NOT VERIFIED: skipped on CPU; the first real test of the CUDA-graph sampler on this repo's current main
streamlit run app/streamlit_app.py --server.address 127.0.0.1
```

Machine notes: `configs/machine/laptop_4050.yaml` only sets performance knobs (rule 5). The 4050 laptop has 6 GB VRAM (the 16 GB is system RAM). The trainer caps VRAM at 4.5 GiB
(rule 6, do not raise it). The old session measured peak training VRAM 0.77 GiB (PROGRESS.md; re-measure). An unknown GPU name falls back to `other_gpu`, which does not block anything.

## 2. What was changed today on the CPU side (all on branch `fix/honest-notices`, tests included)

1. **UI no longer lies.** "Counts match your sentence" is replaced by a warning listing what was *not* followed when the sentence was only partly understood (`service.unfollowed_notes`).
2. **`each/per/every pipe` is a reference, not an extra pipe** (it used to turn "3 pipes with 1 enemy before each pipe" into 4 pipes). It is still refused, with a clear sentence.
3. **Cloud time budget 45 s to 90 s** (`configs/generate/app.yaml`, `cloud.time_budget_s`): the guard cut the count-matching retries on slow CPUs. About page shows the git commit.
4. **Positions from words** (`src/text2mario/text/positional.py`): "3 pipes and 5 enemies, 3 enemies before the first pipe and the last 2 after the last pipe" is rewritten into ordered scenes
   `3 enemies, then 3 pipes, then 2 enemies`. Pipes are ruled out of the enemy scenes (ledger AD8), so before/after is proven by the existing region check on the raw level.
   Supported: `N X before the first R`, `N X after the last R` (R = one reference object kind, exact count given), `N X between them/the pipes` (exactly two R). Refused with a sentence:
   contradictions (3 before + 3 after of 5), vague totals, unknown reference count, `between` with 3+ pipes, parts that cannot fit in their columns. Objects that are neither before nor after
   go somewhere among the pipes (warning `POSITION_MIDDLE`). Windows are shared by need (`adherence.allocate_windows`), not evenly, for these sentences only.
5. **`Trainer.init_from_export`** and `--init-from-export app/model` in `train.py`: fine-tune from the bundle (see section 4). Checked on CPU: the weights load (unit tests compare tensors) and the first two dry-run training losses are 0.015 and 0.005, far below what an untrained noise predictor gives (not measured here, expected near 1).
6. Dataset provenance check (`data/provenance.py`) now accepts the Windows-style paths stored in `data/MANIFEST.json`, so it works on Linux.

## 3. What the GPU laptop should do first (in this order)

1. **Bootstrap + tests + `verify_env`** (section 1). Fix anything that breaks and write it down in `PROGRESS.md`.
2. **Back up first**: any full training checkpoint you create must be published (GitHub Release or cloud storage, with its sha256 in `HANDOFF.md`). The reason the old one is lost is that it lived only on one disk.
3. **Measure** (rule 14): `scripts/bench_app.py`, `python scripts/audit_adherence.py --label gpu_baseline --seeds fresh` (GPU path uses batch_tries 32 and the CUDA graph; the old numbers came from CPU/cloud and GPU).
4. **Positional audit on GPU**: `python scripts/audit_positional.py --label gpu_first --seeds 9301,9302,9303,9304,9305,9306,9307,9308,9309,9310`. On the CPU box the first sentence missed within the 90 s budget (see
   `reports/audit3/`); judge it with the GPU's speed. If the pass rate is low, the lever is the number of redraws (`adherence.max_extra_draws`, `batch_tries`), then the model (section 4).
5. Only then decide on training.

## 4. Training options (all need this laptop; nothing here was run on CPU except 2 dry-run steps)

| Option | Command | Why |
|---|---|---|
| **A. Fine-tune from the bundle, top-2 MiniLM layers unfrozen** | `python -m text2mario.train.train --config configs/ablations/ft_tuned_from_bundle.yaml --init-from-export app/model` | cheapest way to let the encoder tell "one pipe" from "two pipes" (audit2 H5 variant b) without starting over. 6k steps, LR 5e-5. New optimiser, step 0, EMA starts at the bundle. |
| **B. Count-aware structured conditioning, from scratch** | `... --config configs/ablations/text_structured.yaml` (C-struct, 24k steps) | the model's caption cannot say "exactly three"; structured tokens can. Different conditioning path, so it cannot start from the bundle. |
| **C. Encoder tuned + structured** | `... --config configs/ablations/text_both.yaml` (C-both) | variants (b)+(c) together |
| D. Encoder tuned from scratch | `... --config configs/ablations/text_minilm_tuned.yaml` (C-tuned) | cleaner comparison for A |

Use `scripts/launch.py` for long runs, `touch runs/<run>/STOP` for a graceful stop, `--resume <step.pt>` only for runs you started yourself. Evaluate with EMA weights on the **dev** prompts only
(`scripts/eval_dev.py`, `configs/gates.yaml`); the test split is touched once by `scripts/eval_test.py` after a new `FROZEN.json` exists (rules 1, 2). A variant replaces `app/model/` only if it
beats the current model on dev **and** the audits (adherence, positional, playability gates) do not regress; keep the old bundle (`app/model/` in git history, sha in `EXPORT.json`).
Expected wall time per run: unknown, measure the first 200 steps and write it in `HANDOFF.md`.

## 5. Known open problems (honest list)

- Exact positions are only as reliable as the redraw budget allows; on CPU it often runs out (`reason: time budget`). The GPU run decides whether the design is enough.
- "three X" is judged exactly 3 although the frozen model can only be told "a few" (3-4): the planner works around it per window, the model itself does not count.
- `G-P5b` (playability oracle) failed and has a documented fallback; the word "playable" stays forbidden (rule 15) until it passes.
- Gate evidence in `reports/gates/*` and `evidence/*` is a snapshot from the old machine; re-running gates rewrites it.
- `PROGRESS.md` and `HANDOFF.md` had stale statements (updated in this change); trust `git log` over any prose.
