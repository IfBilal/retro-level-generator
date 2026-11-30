# Real-interface test (Claude in Chrome driving the Streamlit page)

What was done: for each sentence a script typed it into the real page, pressed "Generate & Play", waited for the new game iframe, and read **what the game draws**
(the Phaser tile layer for pipes / cannons / question blocks, the enemy and coin sprites) and compared per-place counts (before pipe 1, between pipes i and i+1, after the last pipe)
with what the sentence asked for. Cases are random, fully specific sentences (2-6 pipes, 2-4 placements of coins / enemies / cannons / question blocks, many wordings), fresh seeds.

| Batch | Result in the rendered game |
|---|---|
| 40 sentences, first run | 39/40; the miss was the app itself saying "unmet" (3 kinds in one part, root cause in the model: 0/64 joint exact) |
| 61 sentences after the fixes (planner one kind per window, spare windows, restarts) | **61/61**, the app said "met" for all 61; widths used 57-185 columns |

Bug found only by using the page: the success banner crashed (`NameError`) on every met level; fixed in 25289a3 (the fast suite did not exercise it; the slow real-app UI tests do and now pass).
Command log: `scripts/eval_random_specs.py` (same sentences, python path) agrees: 99/100 then restarts added.
