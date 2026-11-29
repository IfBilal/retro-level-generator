# HANDOVER.md: everything from the 2026-11-21 to 2026-11-29 session, for the RTX 4050 laptop session

Written 2026-11-29 by the Claude Code session that ran on the CPU-only Linux box (`/home/dns/Desktop/AIPROJ`). Audience: the next Claude Code session (and its human)
on the RTX 4050 laptop (16 GB RAM, 6 GB VRAM). Read in this order: this file, `NEW_LAPTOP.md` (bootstrap and training options), `CLAUDE.md` (hard rules), `HANDOFF.md`, the last
`PROGRESS.md` entry. Where this file and the code disagree, the code and `git log` win.

Convention used below: **VERIFIED** = I ran it or read it in this session and saw the result. **CLAIMED** = a repo document or a subagent said it, I did not re-check.
**OPEN** = unknown. Numbers without a source were not measured and must not be quoted (CLAUDE.md rule 14).

---------------------------------------------------------------------------------------------------------------------------------------

## 0. Paste-in prompt for the laptop session (copy this first)

> You are continuing the text2mario project (repo `T361/retro-level-generator`, branch `fix/honest-notices` on top of `main` 7d71183). The previous GPU machine is gone; only the EMA
> weights are published. Read `HANDOVER.md`, `NEW_LAPTOP.md`, `CLAUDE.md`, `HANDOFF.md`. Work as a single agent, no mid-task questions, decide and verify. Treat every claim in those files
> (and every claim of the previous session) as unverified until you re-measure it. Do phases P0 to P3 of HANDOVER.md section 9 first, then run the judgment-day audit loop of section 10
> until its stop condition holds twice in a row. Do not push to `main` without the user's explicit yes (it redeploys the live app). Record every measured number with its command in `PROGRESS.md`.

---------------------------------------------------------------------------------------------------------------------------------------

## 1. The situation in ten lines

1. text2mario: type a sentence, a small diffusion U-Net (18.3 M params, cosine schedule, CFG w 7.5, frozen MiniLM text encoder) generates 16x16-tile windows that are stitched (stride 8) into a Super Mario level, which a Phaser page plays. Streamlit app, deployed on Streamlit Community Cloud (CPU only).
2. The user complained that generated levels **do not follow exact counts or positions** ("one pipe" gave several; "3 pipes and 5 enemies, 3 enemies before the first pipe and the last 2 after the last pipe" must work), and that the app **crashed** (Dice button, `StreamlitWidgetAlreadyInstantiatedError`).
3. Another Claude session (driven by my `AUDIT_PROMPT.md`) had already fixed the Dice crash and most count problems on `main` (audit 1 and audit 2, commits up to 7d71183). I pulled that, verified, and found what was still wrong.
4. Still wrong at the start of my work: the UI said "Counts match" for sentences it had only partly understood; positional phrases were silently dropped (`POSITION_NOT_PLANNED`); "N X before **each** pipe" turned 3 pipes into 4; the cloud time guard (45 s) cut the count retries; no way to see which commit is deployed.
5. I fixed those four (commit 04b4ed1), then built exact positions from words as a **rewrite into ordered scenes** (`src/text2mario/text/positional.py`, commit 51c2d17), a fine-tune start from the published bundle (`Trainer.init_from_export`), and the hand-off documents.
6. **The honest status of positions on the real model: unproven.** On a stand-in sampler (follows captions, wrong 1 time in 3) the whole pipeline met 72/72 and an independent judge agreed every time. On the real model and a CPU it met **1 of 9** runs (details in section 5.3). The GPU laptop must produce the real pass rate.
7. The old GPU machine is dead. `runs/C-main/step_0018000.pt` (the file `FROZEN.json` pins, with optimiser state) is **gone**. `app/model/` (EMA weights, fp16 MiniLM) is the only copy of the frozen model.
8. Nothing of mine is pushed. The live app still runs `main` 7d71183 (CLAIMED: its About page cannot prove it; mine will).
9. The local CPU box is shared and overloaded (load average about 30), so every timing from it is inflated. Do not use CPU timings as evidence of anything except "too slow here".
10. The user wants brutal, contrarian, evidence-first work, small status replies on request ("one word, one liner"), and no needless questions.

---------------------------------------------------------------------------------------------------------------------------------------

## 2. The user and the working rules (read before acting)

- Developer account `T361` (Taimoor); the training code and most commits were authored by `tshaukat25` (a teammate, the one whose session produced `main`). The repo `origin` for my clone is `https://github.com/T361/retro-level-generator.git`. The deployed Streamlit app follows `main` of the repo named in `DEPLOY.md` (T361). **A push to `main` redeploys the live app.** Ask first.
- Style the user asked for in this session: no waffle, status updates as one line when asked ("what you're doing, what's left"), autonomy once scoped, full-depth audits when asked ("judgment day": audit, re-audit, keep going until it holds), explicit proof for every claim, contrarian toward your own work.
- Delegation: in the user's standing preferences the default is **one agent, no subagents, no unasked MCPs**. In this session the user explicitly asked, for the diagnosis task only, for 3 Sonnet 5.5 (medium) subagents plus the Playwright MCP, and I did that. Do not generalise that to other work unless asked again.
- Commit hygiene: conventional messages, small commits, `pytest` before commit, never commit `runs/`, `data/raw/`, `*.pt`, `.env`. The harness appends `Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>`; my two commits carry it. If the user wants a different identity or no trailer for this repo, change it (their memory notes a no-trailer rule for another project, not for this one).
- Shell traps I hit: `pkill -f "<pattern>"` kills your own tool shell if the pattern appears in your command line (exit 144, happened twice): use `pgrep -f "pat[t]ern"` or kill by PID. `sleep N` chained with other commands is blocked by the harness: use `run_in_background` or a short polling loop. Background jobs that must notify you need `run_in_background: true`; `nohup ... &` jobs do not notify.

---------------------------------------------------------------------------------------------------------------------------------------

## 3. Repo map (what lives where)

| Area | Path | Notes |
|---|---|---|
| Rules and spec | `CLAUDE.md`, `docs/docs/00_DECISIONS_LEDGER.md` (outranks all), `docs/docs/*.md`, `docs/STATUS.md` | ledger AD1-AD9 are the audit decisions (counts, exclusive scenes, towers) |
| App | `app/streamlit_app.py`, `src/text2mario/app/service.py` (`LevelService.run`, `validate_prompt`, `WARNING_TEXT`, `unfollowed_notes`) | `fast_forced` = no GPU; guard `time_budget_s` applies on any non-CUDA device |
| Text to scenes | `src/text2mario/text/normalizer.py` (rule-based parser), `text/positional.py` (NEW), `text/structured.py`, `text/minilm_tuned.py`, `data/prompts/lexicon.yaml`, `clamp_table.json` | `Scene.want` holds exact level-level counts; `Scene.caption` is only a bucket ("a few" = 3-4) |
| Adherence | `src/text2mario/generate/adherence.py` | `constraints`, `check_feasible`, `plan_caption`, `evaluate(_both)`, `window_to_resample`, NEW `allocate_windows`, `scene_weights`, `need_columns` |
| Generation loop | `src/text2mario/generate/full_level.py` | window loop, batch candidates (CUDA 32, CPU 7), CUDA graph, budgets `max_attempts` 16, `max_extra_draws` 40, `time_budget_s` |
| Counters | `src/text2mario/eval/count_audit.py` (independent counter, tower rule AD9) and `captions/detector.py` (caption grammar detector) | two counters on purpose; disagreement = a finding |
| Model | `src/text2mario/models/`, `diffusion/`, `train/loop.py` (`Trainer`, NEW `init_from_export`), `train/train.py` (NEW `--init-from-export`) | |
| Configs | `configs/base.yaml`, `cond_main.yaml`, `configs/ablations/` (text_structured, text_minilm_tuned, text_both, NEW ft_tuned_from_bundle), `configs/generate/app.yaml` (all app numbers), `configs/machine/*.yaml`, `configs/audit/adherence.yaml` | |
| Audits and gates | `scripts/audit_adherence.py`, `audit_browser*.py`, `audit_positional.py` (NEW), `gate_p*.py`; evidence in `reports/audit*/`, `evidence/` | |
| Tests | `tests/` (544 per the last upstream commit message, plus 24 of mine), slow marked `slow`, GPU tests skip on CPU | needs `hypothesis` |
| Published model | `app/model/{t2m_ema.safetensors, config.json, minilm/, EXPORT.json}` | sha256s in `EXPORT.json`; step 18000 |

---------------------------------------------------------------------------------------------------------------------------------------

## 4. Chronology of the session (what happened, in order)

| # | When (2026-11-21 onward) | What | Evidence |
|---|---|---|---|
| 1 | 11-21 | User: "pull and run app locally". I cloned `T361/retro-level-generator` into `/home/dns/Desktop/AIPROJ/retro-level-generator`, built a CPU venv from `app/requirements.txt`, started Streamlit on :8501 (HTTP 200). I did not drive the page. | server log |
| 2 | 11-21 | User showed a screenshot of the **Dice crash** and reported counts not followed (one pipe gives many). I diagnosed the crash (line 81, `st.session_state.seed` written after the widget exists) and wrote the audit mission brief `/home/dns/Desktop/AIPROJ/AUDIT_PROMPT.md` for another Claude with the Playwright MCP. | file exists (outside the repo, not on GitHub) |
| 3 | 11-21 to 11-27 | **Another session** ran that brief: branch `audit/prompt-adherence` then `audit2/fixes`, all merged on `main` (41 commits). It built the adherence harness, planner, resampling, count-aware UI, fixed the crash (`on_click` callback), CUDA-graph sampler, 544 tests, mutation audit (68/69 injected bugs caught), deployment gate, reports `reports/audit/`, `reports/audit2/`. | `git log`, reports |
| 4 | 11-28 | User asked for the last commit; I fetched: `main` = 7d71183 (11-27 22:34 PKT). | `git log origin/main` |
| 5 | 11-28 | "Check state, judgment-day audit, how it works": I pulled, read HANDOFF/PROGRESS, ran the fast suite (355 passed, 1 failed because `data/processed/` was absent on a bare clone), and probed the real model on fresh seeds (section 5.1). | section 5 |
| 6 | 11-28 | User redirected to the Streamlit deployment, repo readiness for a GPU laptop, and exact positions. At their explicit request I launched **3 Sonnet 5.5 (medium) subagents**: (a) Playwright audit of the deployed site, (b) repo portability audit, (c) positions design. Reports in section 5.2 and 5.4. | agent outputs summarised below |
| 7 | 11-29 | User approved fixes 1-4: commit 04b4ed1. | git |
| 8 | 11-29 | User: the laptop is an RTX 4050, 16 GB RAM; do everything possible on this side; training/encoder changes will happen on that laptop; only best-fit weights are on GitHub. I built positional rewrite, window allocation, `init_from_export`, audit script, `NEW_LAPTOP.md`, and bootstrapped data on this box. Commit 51c2d17. | git |
| 9 | 11-29 | Real-model position runs on CPU: 0/6 within budget, 1/3 with a 1500 s budget (section 5.3). | `reports/audit3/first/` (uncommitted until this file is committed) |
| 10 | 11-29 | This `HANDOVER.md`. | |

---------------------------------------------------------------------------------------------------------------------------------------

## 5. Findings, with evidence and confidence

### 5.1 My own probes of the real model (CPU, fast mode, w 7.5, width 48, fresh seeds 9101-9104; independent counter `eval/count_audit.independent_counts` on the RAW grid `[:, 3:3+48]`)

| Prompt | Result per seed | Verdict |
|---|---|---|
| "flat ground, one pipe, then several coins and a staircase" | pipes 1,1,1,1 | VERIFIED correct pipe count 4/4 (I did not check coins/staircase) |
| "exactly two pipes" | 2,2,2,2 | VERIFIED 4/4 |
| "no pipes" | 0,0,0,0 pipes; one seed had 4 enemies (not asked) | VERIFIED pipes 4/4 |
| "a single pipe and no enemies" | pipes 1,1,1,1; enemies 0,0,0,**2** (seed 9104, 572 s) | VERIFIED a "no enemies" miss: investigate whether the app flagged it `unmet` (the run likely hit the time budget) |
| "a tube" (synonym) | pipes 2,1,1,1 | VERIFIED 3/4 |
| "three enemies and one cannon" | enemies 2,2,2,2 | **UNRESOLVED**: my counter says 2, the app may have said met by its detector; I never compared the two counters. Check `adherence.anchors` vs `independent_counts` on these seeds (9101-9104) before calling it a model failure. |

Timings 25-572 s per level on this box: meaningless (load average about 30), do not quote.

### 5.2 Deployed site (subagent (a), Playwright MCP, `https://retro-level-generator-24i301524i3166-seb-aiproj.streamlit.app/`, seed 1234, default settings) - CLAIMED by the subagent, I did not re-run it
- Awake, loads in about 30 s, no build or import errors, game iframe present (800x576 canvas, non-blank). Console noise only (heap 404, api 403/404).
- Prompts: (a) example sentence: 1 pipe, 6 coins, 1 staircase per the app's counter (25 s); (b) "exactly two pipes": 2 (14 s); (c) "three pipes and five enemies": 3 pipes and 5 enemies from a screenshot (31 s); (d) "3 enemies before the first pipe and 2 enemies after the last pipe": **wrong**: 0 pipes, 3 enemies, and the panel said "Counts match (enemy: asked 3, got 3)"; (e) "a single pipe and no enemies": 1 pipe, 0 enemies (20 s); (f) Dice x5 then "full floor with two pipes and a few enemies": 2 pipes, 4 enemies (40 s).
- Same prompts locally on CPU: the guard fired ("time limit was reached first", enemy asked 5 got 3). The subagent said the cloud was "about 5x faster" than this box: **I distrust that** (this box was overloaded). It is evidence that the cloud finished under 45 s, not that it is fast.
- Not proven: which commit is deployed (About showed none; now fixed in my branch), playability, adherence over many seeds.

### 5.3 Exact positions on the real model: the result I care about most (VERIFIED, all on this overloaded CPU)
- Sentence S1 = "put 3 pipes and 5 enemies, 3 enemies before the first pipe and the last 2 enemies after the last pipe" (rewritten to `3 enemies, then 3 pipes, then 2 enemies`), seeds 9301-9303, 90 s budget: **0/3**, each `reason: time budget` (pipes 2/3/2, enemies before the first pipe 5/5/4 instead of 3).
- Sentence S2 = "two pipes, 3 enemies between them" (rewritten `1 pipe, then 3 enemies, then 1 pipe`), seeds 9301-9303, 90 s: **0/3**, `time budget`.
- Budget 1500 s (`/tmp/claude-1000/long.py`): S1 seed 9301: unmet after 1019 s, **`adherence budget exhausted`**, 6 attempts, 15 draws; S1 seed 9302: unmet after 780 s, same reason, 4 attempts, 20 draws; S2 seed 9302: **met** after 124 s.
- Reading: time was not the only limit. The loop stops on `adh_draws >= max_extra_draws (40)`: every whole-level attempt redraws all windows from the offending one to the end (`adh_draws += n - k`), so 4-6 attempts burn the cap. Enemies before the first pipe are drawn too many (5 instead of 3): the model over-draws enemies ("a few enemies" gives 6-9 per MODEL_RCA H3). **This is a hypothesis, not a diagnosis.** Next test: raise `adherence.max_extra_draws` and see whether S1 converges; then look at which window owns the extra enemies and whether the redraw targets it (`window_to_resample`).
- Stand-in sampler (`tests/test_positional.py::_noisy_sampler`, reproduced by `/tmp/claude-1000/sim.py`): 72/72 met with the independent judge agreeing every time. This proves the **logic** (rewrite, regions, resampling, judge agree), not model performance: the stand-in obeys captions far better than the real model.

### 5.4 Repo portability (subagent (b), CLAIMED, partly re-verified by me)
- The bundle in `app/model/` runs the app (VERIFIED: the app ran on it).
- Lost for good: `runs/C-main/step_0018000.pt` (optimiser, RNG, sampler state, sha256 f471e2a5...), all other `runs/*`. No LFS, release or drive link exists. A resume is impossible; a fine-tune from the EMA weights is possible; exact reproduction is not.
- Gaps that a bare clone hits (VERIFIED where marked): `data/processed/` absent so 1 test fails (VERIFIED); `hypothesis` is imported by 3 test files but not installed by `requirements-dev.txt` (VERIFIED: collection error); `data/MANIFEST.json` stores Windows paths `data\source\...` so provenance failed on Linux (VERIFIED, fixed in `data/provenance.py`); `fetch_data.py` rewrites that manifest so `git checkout data/MANIFEST.json` afterwards.
- CUDA torch: `requirements.txt` suggests cu126; `PROGRESS.md` says only the cu132 index had torch 2.15.0 for the old 3060 Ti machine. For the 4050 this is OPEN: run `pip index versions torch --index-url https://download.pytorch.org/whl/cu132` (and others) and pick what works with the installed driver.
- GPU names: `hw.detect_machine()` returns `laptop_4050` for "4050" in the device name; any other name gives `other_gpu` (no machine YAML needed). VRAM cap 4.5 GiB (`train.vram_cap_gib`, rule 6). The 4050 laptop has 6 GB VRAM per `configs/machine/laptop_4050.yaml`'s comment (the user said 16 GB RAM; confirm the VRAM with `nvidia-smi`).
- The old session's measured peak training VRAM 0.77 GiB is CLAIMED (PROGRESS.md), re-measure.

### 5.5 Positions design analysis (subagent (c), CLAIMED, I implemented its option A in a different, simpler form)
- Before my change the normalizer kept totals (3 pipes, 5 enemies) but threw the split away (`POSITION_NOT_PLANNED`, normalizer lines ~374/380/445), and the UI still printed "Counts match".
- Per-window exactness of the frozen model (MODEL_RCA H3, CLAIMED, 20 seeds at width 16): one pipe 65% exact, two pipes 25%, one enemy 55%, two enemies 35%, "a few enemies" 0% in 3-4 (it draws 6-9).
- Options ranked by the subagent: (A) spec parse + window planning + raw verify + bounded resample (chosen); (B) RePaint of a placed skeleton (hook exists, general mask missing, seams); (C) deterministic post-placement as a labelled REPAIR (violates ledger AD3 and rule 8 unless amended); (D) retrain with count-aware captions (GPU, new FROZEN).

---------------------------------------------------------------------------------------------------------------------------------------

## 6. What I changed (all tested; branch `fix/honest-notices`, 2 commits ahead of `main` 7d71183, NOT pushed)

### Commit 04b4ed1: honest UI, "each", budget, version
- `src/text2mario/app/service.py`: `NOT_FOLLOWED`, `unfollowed_notes(norm)`: plain sentences for ignored/approximated parts (position, unknown words, themes, empty scene, duplicate topic, clamped amounts).
- `app/streamlit_app.py`: `adherence_notice(level, unfollowed)`: if counts are met but something was not followed, show a **warning** "Only part of your sentence was followed ..." instead of the green "Counts match" banner; same appendix on unmet. About page shows `git_sha()[:12]` ("unknown" without `.git`).
- `src/text2mario/text/normalizer.py` (`is_ref`): `each|per|every` before a noun makes it a reference, not a count (3 pipes stay 3). The sentence is still refused by `UNSUPPORTED_PHRASE:each`, with a sentence.
- `configs/generate/app.yaml`: `cloud.time_budget_s` 45 -> **90** (unmeasured choice; reason: the guard cut count retries on slow CPUs, the deployed slowest run was about 40 s, so 45 s was close). Docs/README/DEPLOY updated; `tests/test_service_paths.py` expectations 45.0 -> 90.0.
- Tests in `tests/test_position_and_flat.py`.

### Commit 51c2d17: exact positions, fine-tune start, hand-off
- **`src/text2mario/text/positional.py`** (new, read its docstring): `rewrite(text)` called from `normalizer._split_scenes` before the start/end rewrite. Grammar (regexes at the top): `N X before the first R`, `N X after the last R` (ent and ref nouns optional where inferable, "the last N" lead-ins), `N X between them / the pipes / the two pipes`, `N X between the first and (the) second R`. Totals come from the rest of the sentence parsed by `normalizer._scene`. Output examples: S1 -> `3 enemies then 3 pipes then 2 enemies`; remaining objects of a total that is neither before nor after go in the pipe scene (warning `POSITION_MIDDLE`, listed as "not followed" in the UI). Refusals travel as `CONTRADICTION_POSITION:<sentence>` and are raised by `adherence.check_feasible`: before+after > total, vague totals, unknown reference count, `between` with 3+ pipes (say "first and second"), a total that leaves objects with no place, before/after mixed with between, reference noun missing after "the last". **Any leftover position word after cutting the clauses (`_LEFTOVER`) returns None so the old path (and its warning/refusal) applies**: this fixed a regression where "the rest after the 4th pipe" vanished.
- Why this works at all: with `exclusive_scenes` (ledger AD8) an object asked for only in one scene is forbidden in the others, so pipes are forbidden in the enemy scenes: "before the first pipe" and "after the last pipe" become region facts that the existing raw-level verifier checks.
- `generate/adherence.py`: `need_columns`, `scene_weights` (only when `POSITION_PLANNED` is in `norm.warnings`), `allocate_windows` (spare windows to the scene whose needed columns are least covered; scene 0 owns 8 extra columns), `scene_for_windows_like`, and a per-region capacity check in `check_feasible` (e.g. 3 pipes need 24 columns at `capacity_per_16_cols` pipe 2). `generate/full_level.py: scene_for_windows(captions, n, weights=None)` (None = the old even split, so every non-positional sentence behaves exactly as before). At width 48 S1 gets windows `[0,1,1,1,2]` (regions 0-16, 16-40, 40-48).
- `train/loop.py: Trainer.init_from_export(bundle_dir)`: loads unet + adapter (into `.proj` for the tuned encoder) and sets the **EMA shadow** to the same weights; step 0, fresh optimiser; probe check against the loaded MiniLM; logs `init_from_export` to `events.jsonl` (rule 12). `train/train.py`: `--init-from-export DIR` (exclusive with `--resume`). `configs/ablations/ft_tuned_from_bundle.yaml`.
- `data/provenance.py`: accepts backslash paths in the manifest.
- `scripts/audit_positional.py`: 7 sentence cases, judge independent of the detector (pipes by left column, enemies by tile), CSV-like rows + Wilson CI. `tests/test_positional.py` (20 tests), `tests/test_init_from_export.py` (2 tests, need `data/processed` and `models/minilm`).
- `NEW_LAPTOP.md`, `HANDOFF.md`, `PROGRESS.md`, `README.md` pointers.
- Uncommitted at the time of writing: `reports/audit3/first/` (the CPU real-model rows), this file.

### Test state (honest)
- Fast suite after bootstrapping the data on the CPU box: the run on the pre-fix tree had exactly 2 failures, both `tests/test_position_and_flat.py` headline tests, both caused by my rewrite swallowing "the rest after the 4th pipe". Fixed (`_LEFTOVER`), then I re-ran only `tests/test_position_and_flat.py` and `tests/test_positional.py` (38 passed). **I did not re-run the whole suite after that fix.** Do it first (`pytest -q -m "not slow"`).
- The slow UI test `tests/test_app_ui.py::test_valid_prompt_produces_a_level_and_a_badge` failed once in a combined run (AppTest 180 s timeout on the overloaded box) and passed alone (135 s). Treat as load, but re-check on the GPU.
- Nothing GPU-specific ran (`tests/test_cuda_graph.py` skips on CPU).
- I never re-drove the **UI in a browser** after my notice/caption changes (AppTest only). The server at :8501 on the CPU box was started before my edits and shows old code: restart it.

---------------------------------------------------------------------------------------------------------------------------------------

## 7. Environment notes for the laptop

```bash
git clone https://github.com/T361/retro-level-generator.git && cd retro-level-generator
git checkout fix/honest-notices        # only after the branch is pushed; otherwise ask the user how to transfer it (git bundle / patch / zip)
```
The branch is **local to the CPU box**. Transfer options if it is not pushed: `git bundle create handover.bundle main..fix/honest-notices` on the CPU box and `git pull handover.bundle fix/honest-notices` on the laptop, or push the branch (not `main`) to the remote.

Bootstrap steps and which were verified are in `NEW_LAPTOP.md` section 1. Short form: venv (py3.12), CUDA torch 2.15.0 (index OPEN), `pip install -r requirements-dev.txt streamlit hypothesis`, `export PYTHONPATH=src`, `fetch_data.py`, `build_index.py`, `make_splits.py --check`, `fetch_models.py`, `git checkout data/MANIFEST.json`, `verify_env.py --quick`, `pytest -q -m "not slow"`.

---------------------------------------------------------------------------------------------------------------------------------------

## 8. Open problems, ranked (each: evidence, hypothesis, next test, acceptance)

1. **Exact positions do not converge on the real model (S1 0/2 with 1500 s; S2 1/1).** Hypotheses: (h1) `max_extra_draws` 40 is exhausted by whole-level redraws from window k; (h2) the model over-draws enemies, so "exactly 3 before the first pipe" needs many candidates (GPU batch 32 helps); (h3) the first scene (16 columns at width 48) gets too little room or the end scene (8 columns) is too tight; (h4) a pipe cut at a window seam shifts the "first pipe" column. Tests: on GPU run `audit_positional.py` at widths 48 and 80, 10 seeds, with `max_extra_draws` 40/120/400; log per-attempt `unmet` (already in `verification.attempt_log`). Acceptance: S1 and S2 >= 90% of 10 fresh seeds on GPU within the GPU time budget, or a measured statement of the best achievable and the model change needed.
2. **Two counters can disagree** (section 5.1 "three enemies and one cannon"). Test: for seeds 9101-9104 print `adherence.anchors(content)` vs `independent_counts` vs the app verdict. Acceptance: any disagreement is explained or fixed; the app must never say "met" when the independent counter says otherwise.
3. **"No enemies" miss on one seed** (9104). Test: replay with the GPU path; read `verification.adherence`. Acceptance: if the app said met while 2 enemies were present, it is a verifier bug (top priority).
4. **The 90 s cloud budget is a guess.** Measure Streamlit Cloud wall time for the hardest sentences (the Playwright audit of the deployed site, section 10), watch Streamlit's own limits and a concurrent second visitor (one cached `LevelService` is shared; the budget is wall-clock). Acceptance: no run needs more than the budget in a normal session, or the guard degrades gracefully with a message.
5. **Retraining questions the user raised**: whether the encoder can be fine-tuned to separate counts. Options A-D in `NEW_LAPTOP.md` section 4. Nothing was trained. Rules: dev-only selection, FROZEN entry before any ship, never touch the test split (rules 1, 2).
6. **No full checkpoint exists** after the first new training run: publish it immediately (Release or cloud storage) with its sha256 in `HANDOFF.md`.
7. **Playability**: `G-P5b` failed (jar agreement 0.663), so "playable" is forbidden wording (rule 15); the UI says "route found (not a guarantee)". Positional levels are not additionally checked for a route beyond the normal loop.
8. **Docs drift**: `docs/STATUS.md` still says "Updated 2026-11-20"; `reports/audit/AUDIT_REPORT.md` and `reports/audit2/` pre-date my changes; `VIVA_GUIDE.md` drill 18 mentions 45 s (now 90 s). Fix when touching them.
9. **`requirements-dev.txt` misses `hypothesis`**; add it (one line) and note the CUDA torch index in `requirements.txt`.
10. **Deployed app is behind** (it runs 7d71183 until a push). Decide with the user when to merge.

Things I considered and did NOT do (so you do not assume they exist): positional control for other reference objects than the pipe; "before the last pipe"/"after the first"; per-pipe ("each") placement; RePaint skeletons; post-placement repairs; any retraining; a Playwright re-audit of the deployed site after my changes; a fix for the model over-drawing enemies.

---------------------------------------------------------------------------------------------------------------------------------------

## 9. Phased plan for the laptop session

**P0 Bootstrap (about 1 h).** `NEW_LAPTOP.md` section 1. Acceptance: `verify_env --quick` prints machine `laptop_4050`; `pytest -q -m "not slow"` fully green; `pytest tests/test_cuda_graph.py` runs (not skipped) and passes. Write failures and fixes in `PROGRESS.md`.

**P1 Safety net (before anything else).** Create the first full checkpoint from the bundle (`--init-from-export`, 200 steps, STOP file) just to prove the loop, publish it (Release/cloud) and record the sha. Re-export with `scripts/export_cloud_ckpt.py` only if you changed the model (it needs a full checkpoint; there is none yet for the frozen model, so **do not overwrite `app/model/`** unless a new FROZEN entry exists).

**P2 Measure (rule 14).** `scripts/bench_app.py`; `scripts/audit_adherence.py --label gpu_baseline --seeds fresh` and the example/ordering subsets; GPU timing for width 48/80 fast and full; VRAM peak. Acceptance: numbers with commands in `PROGRESS.md`; compare with the CPU claims in `reports/audit/` and `reports/audit2/`.

**P3 Positions on GPU.** `scripts/audit_positional.py --label gpu_first --seeds 9301,...,9310` for all 7 cases at widths 48 and 80; analyse failures per open problem 1; adjust `max_extra_draws`, candidate batch size, redraw targeting. Keep the stand-in test green. Acceptance: open problem 1.

**P4 Verifier integrity.** Open problems 2 and 3. Add a cross-check test that the two counters agree on a set of real generated grids (save a fixture of 20 raw grids).

**P5 Decide on the model.** Only if P3 shows the constraint layer cannot reach the targets. Order: (A) `ft_tuned_from_bundle.yaml` 6k steps; (B) `text_structured.yaml` 24k from scratch; (C) `text_both.yaml`. Measure steps/s on the first 200 steps, write the ETA. Select on dev only (`scripts/eval_dev.py`, `configs/gates.yaml`); never look at test numbers. A candidate replaces the frozen model only after: dev win, positional/adherence audits not worse, G-P3..P7 gates not worse, a new `FROZEN.json` entry, and the one-shot test through `scripts/eval_test.py`.

**P6 App and deployment.** Restart the local app; re-drive the UI with Playwright (notices, positional sentences, Dice 30x, the 3 viewports); then, with the user's yes, merge and push, wait for the deployment and run `scripts/gate_p8.py <URL>` and `scripts/audit2_deployed_prompts.py` against it.

**P7 Docs.** Update `HANDOFF.md`, `PROGRESS.md`, `docs/STATUS.md`, the report/slides numbers if they change (`scripts/build_report.py`, `build_slides.py`, `make_figures.py`), keep this file's section 5 truthful.

---------------------------------------------------------------------------------------------------------------------------------------

## 10. Judgment-day audit protocol (use this loop; stop only when the stop condition holds twice)

Round structure: (1) run everything on the current code and record raw numbers; (2) list defects by severity with evidence files; (3) fix the top defect at its root, add a regression test; (4) re-run and diff against the previous round and the baseline; (5) attack your own fix with new prompts and seeds; (6) contrarian pass: assume the counter, the judge and your own previous report are wrong, check them against hand-built grids and screenshots.

Audit streams (run all each round):
1. **Parser fuzz**: the 4,000-sentence generator in this session (section 11 appendix shape): accepted sentences must satisfy `sum(scene counts) == stated totals`; refused sentences must carry a sentence; no exception; no silent drop. Add 200 adversarial wordings (typos, caps, synonyms from `lexicon.yaml`, "a/an + plural", digits vs words, trailing punctuation, Unicode, 400-character limit, emoji, HTML).
2. **Verifier integrity**: independent judge (`audit_positional.judge`, `count_audit`) vs the app verdict on 200 real generated levels. Zero cases of app=met and judge=fail.
3. **Real-model pass rates**, per sentence, 10 fresh seeds, Wilson CI clustered by level (rule 16), fast and full modes, widths 48 and 80, GPU and cloud-profile CPU.
4. **Determinism**: same prompt+seed+settings gives a byte-identical level (`scripts/check_determinism.py`); CUDA graph vs eager equal (`tests/test_cuda_graph.py`).
5. **Browser** (Playwright): every control; 30 Dice clicks; notices correct for partial understanding; the game iframe loads and the displayed level equals the generated one; three viewports; offline.
6. **Deployed site**: same prompts as 5.2 plus the positional sentences; record time, notice text, console errors; compare with the commit hash on the About page.
7. **Regressions**: full fast suite, slow suite, relevant gates, mutation audit (`scripts/audit_tests_mutation.py`) on the new modules (`positional.py`, `allocate_windows`).
8. **Docs truth**: every number in `PROGRESS.md`, `NEW_LAPTOP.md`, this file re-derived or marked unmeasured.

Targets to write down BEFORE round 1 (do not lower them silently): exact counts 0-3 per object >= 90% of seeds; ordering ("then") and negation 100%; positional sentences S1/S2 >= 90% on GPU; example sentence 10/10; refusals 100% clear; zero uncaught exceptions; determinism 100%.

Stop condition: all targets met with evidence in two consecutive full rounds without code changes between them, or a measured, documented proof that a target is out of reach for the frozen model plus the best achievable alternative.

---------------------------------------------------------------------------------------------------------------------------------------

## 11. Appendix

### A. Commands that worked this session (CPU box, venv `.venv`, `PYTHONPATH=src`)
```bash
.venv/bin/streamlit run app/streamlit_app.py --server.headless true --server.port 8501
.venv/bin/python -m pytest -q -m "not slow" -p no:cacheprovider
.venv/bin/python scripts/audit_positional.py --label NAME --cases user_example,between --seeds 9301,9302,9303
PYTHONPATH=src python -m text2mario.train.train --config configs/ablations/ft_tuned_from_bundle.yaml --init-from-export app/model --dry-run --run-dir /tmp/x   # 2 steps, loss 0.015 then 0.005 on CPU
python scripts/fetch_data.py && python scripts/build_index.py && python scripts/make_splits.py --check && python scripts/fetch_models.py
```
Examples to try in the normalizer without generating (instant): `normalize("3 pipes and 5 enemies, 3 enemies before the first pipe and 2 after the last pipe")`, then `adherence.check_feasible(n, 48)`.

### B. Measured today (with sources)
- Fast suite pre-fix: 355 passed, 15 skipped, 1 failed (bare clone, no `data/processed`), `-x` stopped there. After bootstrapping the data: the pre-fix tree failed 2 tests (fixed). Whole suite not re-run since.
- Positional fuzz: 3,543 accepted / 208 refused / 0 mismatches / 0 unrewritten (seed 11, 4,000 generated sentences, width 80). Refusal reasons seen in a grid sweep at widths 48/80: 4 pipes do not fit in their part (18 cases at 48), 3 enemies do not fit in an 8-column last part (6 cases at 48); at width 80 none.
- Stand-in sampler pipeline: 72/72 met, judge agrees.
- Real model, CPU, loaded box: 0/6 within 90 s; 1/3 with 1500 s.
- Fine-tune start: bundle weights load (tensor equality tests), first two dry-run losses 0.015 and 0.005.

### C. Things the docs claim that I did not verify
- "630/630 adherence on fresh seeds" and "100/100 held-out prompts" (`reports/audit2/`): CLAIMED. Re-run on GPU (P2).
- Deployment gate "5/5" and mutation audit "68/69": CLAIMED.
- Seam ratio 1.54 (limit 1.3) and the failed gates G-P3/G-P4/G-P5/G-P5b: CLAIMED from `docs/STATUS.md`.

### D. Decisions the user still owes (ask at the right moment, not mid-task)
1. Merge `fix/honest-notices` into `main` and push now (redeploys the live app) or after the GPU measurements?
2. Commit identity/trailer for this repo (my commits carry the harness co-author line).
3. Is 90 s the wanted cloud budget, or should slow prompts fall back to a labelled message sooner?
4. Whether a retrained variant may replace the frozen model for the submission (needs a new FROZEN entry and the one-shot test; the deadline in the docs was 6 Dec 2026).

### E. File index of this session's artefacts
- `/home/dns/Desktop/AIPROJ/AUDIT_PROMPT.md` (outside the repo): the audit mission brief used by the other session.
- `/tmp/claude-1000/probe.py`, `long.py`, `sim.py`: my ad hoc probes (not in the repo; `sim.py` and the fuzz are described in section 5.3 and B; rebuild from `tests/test_positional.py` if needed).
- `reports/audit3/first/{rows.jsonl,RESULTS.md,LONG_RUN.md}`: the CPU position runs (90 s budget: 0/3 and 0/3) and the three 1500 s runs.
