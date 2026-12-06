# Root-cause analysis: where do wrong levels come from?

Machine: RTX 4050 Laptop (6 GB), torch 2.14.1+cu126, frozen model `step_0018000` (EMA, fp16 bundle), fast mode (25 DDIM steps), CFG w = 7.5 unless stated.
Everything below was measured on this machine; commands and raw rows are in `reports/exact_count_eval/`. Counting uses a judge written for this audit
(`scripts/eval_exact_counts.py`, `scripts/eval_positions.py`), not the repo's detector, and judges **what the player sees** (the repaired display grid) as well as the raw grid.

## 0. Short answer

| Stage of the pipeline | Is it a source of wrong levels? | Evidence |
|---|---|---|
| **Sentence -> meaning** (rule-based parser) | **Yes, and the largest source of *silent* errors.** Eight kinds of silent misreading, all fixed and fuzz-tested | section 1 |
| **Caption vocabulary** (what the model was trained to be told) | A limit, not an error: 3 and 4 share "a few", 5 to 9 share "several" | E1 |
| **Training data labels** | **No.** The caption is literally true in 100 % of the checked windows for one / two, 3-4 for "a few" | E1 |
| **Text encoder** (MiniLM + adapter) | **No.** A linear probe recovers the count bucket from the frozen states with 99 to 100 % accuracy on unseen captions | E4 |
| **U-Net (the model itself)** | **Yes: it cannot count.** One window, "two enemies": exactly 2 in 18 to 35 % of draws; "a few enemies" averages 7.3 where the data averages 3.4 | E1, E2 |
| **Guidance scale w = 7.5** | **Yes: it amplifies the bias.** "a few enemies": mean 3.55 at w = 1 (data 3.44), 7.0 at w = 7.5; "three pipes" exact 47 % at w = 1, 5 % at w = 7.5 | E2 |
| **Model structure defects** | **Yes.** Pipe fragments in 25 % of raw windows (4 % in real data), tall double-lip pipes 6.7 % (0 % real) | E3 |
| **Planner + search** (plan counts per window, draw 32 candidates, keep the first exact one) | This is what makes counts right; its limits are budgets and time | sections 3, 4 |
| **Verifier** | **Yes, three defects found and fixed** (fragments counted as pipes, enemy standing over a pipe counted as "after", raw vs displayed disagreement) | section 2 |
| **UI** | **Yes, four wording defects found and fixed** | section 5 |

So: **the model alone is not accurate about numbers and cannot be made to be by prompting.** The product gets exact numbers because a deterministic layer plans the counts
per window, draws many candidates, checks the generated tiles and redraws; that layer, the parser in front of it and the verifier behind it are where the remaining
errors were, and they are now measured and mostly closed.

## 1. Sentence -> meaning (found by reading 70 realistic sentences, then by generative fuzzing)

Silent misreadings (the sentence was accepted but a different level was built), each now fixed with a regression test:

| Sentence | What was built | Cause |
|---|---|---|
| "4 pipes and 3 enemies, *enemies* on the far left" | 2 enemies | a bare plural repeat reset the explicit count to the default |
| "5 pipes and 4 enemies but *the enemies* should come after all the pipes" | 2 enemies, position ignored | same, plus "after all the pipes" unknown |
| "make 4 enemies and 3 pipes, all the enemies after the last pipe" | 2 enemies | "all the enemies" read as a bare plural |
| "3 pipes and 3 enemies, the last enemy after the last pipe" | 4 enemies | "the last enemy" counted as an extra enemy |
| "2 enemies in front of the first pipe and 2 behind the last pipe" | 6 pipes, 2 enemies | synonyms unknown, "first pipe" counted as a pipe |
| "the first enemy before the first pipe and the second enemy after the last pipe" | positions ignored | ordinals unsupported |
| "between 2 and 4 pipes" | 4 pipes | range read as a position phrase |
| "five pipes and five enemies, one enemy after each pipe" | **an enemy lost** | more than 8 ordered parts were silently merged |

Result: 18 sentence styles x 10 seeds on the real model: 180/180 correct (judged on the displayed level); two generative fuzz tests (2,770 position sentences, 1,500 plain
sentences) find 0 misreadings, and injected bugs are caught (tests/test_positional_fuzz.py, tests/test_normalizer_fuzz.py).

## 2. Verifier (found while judging the real model)

1. Pipe fragments (a lone `>`, or a body fused into a block cluster) were counted as pipes: right levels were "unmet" after 15 to 17 s of futile resampling.
2. The region border can cut through a pipe: an enemy standing on the last pipe's right half was counted as "after the last pipe" (the app said "met").
3. Raw and displayed grids can differ (the sanitizer deletes broken pieces): the audit judge now reports both.

## 3. Model (E1 to E4)

See `rca/RCA_TABLES.md` and `rca/E4_*.json`.

## 4. UI (found by driving the app in Chrome)

False banner "NOT everything you wrote was applied: several became a few" for exact numbers of 5 or more; misleading preview text promising an "unconditioned level" that is never
built; a stray "unknown words" fragment; the default width 48 refused sentences that need more room (now widened automatically and the page says so).

(final measurements: see the end of this file)

## 5. Final measurements (RTX 4050, fast mode, frozen model)

Settings differ by row: the 630-prompt re-audit script (`audit_adherence.py`) cannot switch "Only what I describe" on, so it ran with it **off**; the exact-count and position grid scripts default to **off** (`--only-described on` switches it on); the random-specification and teacher-style runs and the web-page runs use it **on**. Read each row with that in mind.

| Evaluation | Result |
|---|---|
| 630-prompt re-audit, pristine seeds 7000-7009 (team's audit script) | 628/630; the 2 misses were a lone half pipe in the floor, now repaired |
| 24 sentence styles x 8 seeds at width 80 (`final_w80`): counts, before/after/between, ordinals, coins / cannons / gaps per place | 183/184 exact; the one miss was reported "unmet" by the app itself (budget); the dense 3-kind sentence is refused at 80 and auto-widened by the app |
| Same styles at width 112 (`final_w112`) | 192/192 exact |
| Counts grid (`final_counts`): 4 pipes + 3 enemies | 30/30 at widths 80 and 112, median 3.9 s / 5.6 s |
| Raw model, same prompts, no planner | 0-5% exact for numbers above 2: the model alone does not count |
| CPU only (cloud profile), 3 sentences | all met in 25-36 s (budget 90 s) |
| Chrome, real UI, the 4-kind coins/enemies/pipes sentence | auto-widened to 112, every part matched, ruled-out kinds listed |

Limits: some dense sentences end "unmet" inside the time budget and the page says exactly what is unmet; chunks of floor are not counted; beatability is not proven.

## 6. Exact placement stress (random fully specific sentences)

`scripts/eval_random_specs.py`: 2-6 pipes, 2-4 placements of coins / enemies / cannons / question blocks ("N <object> before the first pipe / between the 2nd and 3rd pipe / after pipe 5" in many wordings), judged on the player-visible level; anything not asked for must be absent.

| Run (fresh seeds) | Result |
|---|---|
| rand80 (seed 777), rand100 (seed 31337), coins/enemies/cannons | 80/80, 100/100 |
| rand100 (seed 5150) incl. question blocks, before the last fix | 98/100 (the 2 misses: question blocks) |
| same 100 sentences after the fix | **100/100**, app "met" never disagreed with the judge |
| all position / count cases at width 80 (4 seeds x 28 cases) | 112/112 |

Root causes found by this stress (all fixed): (1) a part with 3 objects got a single window and the caption can only say "a few" (~7); (2) the second floor row fused to a cannon base was reported as a block cluster and burned the draw budget; (3) the training data holds the USED question block ~4x more than the '?' block (202 vs 53 tiles in a sample), so the model draws question blocks mostly as the used variant: both are counted (the caption word covers both) and the display shows '?' (raw grid untouched).
Encoder: not a cause (E4). Model: cannot count (E1/E2), the planner and verifier supply exactness. Parser: several silent misreadings, fixed and fuzz-tested.
