# Local demo guide (RTX 4050 laptop, offline)

Start: `scripts/demo_local.sh` (preflight + warm-up + app at http://127.0.0.1:8501). Everything runs offline (model and text encoder are in `app/model/`).
Measured here: model loads in ~7 s, a plain sentence builds in 3-4 s, a dense placement sentence in ~8 s (fast mode, GPU).

## Sentences verified in the real page (exact in the drawn game)
- `4 pipes and 3 enemies`
- `3 pipes and 5 enemies, 3 enemies before the first pipe and 2 enemies after the last pipe`
- `5 pipes, 3 coins between the first and second pipe, 2 enemies between the third and fourth pipe and 1 enemy before the first pipe`
- `4 pipes, 3 coins and 3 enemies, 2 coins between the first and second pipe, 1 coin after the last pipe, 1 enemy before the first pipe and 2 enemies after the last pipe`
- `a pipe, then 3 coins, then 2 enemies`
- `2 pipes, 1 cannon between the pipes` / `3 pipes and 2 gaps` / `a flat level`

## What to say honestly
- Exact numbers and places come from the planner + checker around the model (the raw model cannot count: see `reports/exact_count_eval/RCA.md`).
- Every level is checked on the generated tiles; if something cannot be met the page says exactly what.
- "Route found" means *probably beatable*, not proven.
- Question blocks are drawn as ? blocks on screen (the model mostly draws the used variant).
- Unsupported shapes are refused with a rewrite hint, never guessed. Keep one part to about 6 objects or fewer.
