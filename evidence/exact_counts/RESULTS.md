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

## Teacher-style sentences in the real page (hand-written, not generated)
~98 distinct natural sentences (casual wording, synonyms, typos, vague words, "then" order, positions, gaps, impossible / unsupported asks that must be refused or flagged),
typed into the real page; the drawn game (tile layer + sprites) was read and judged against what each sentence asks for.

| Run | Result |
|---|---|
| 78 sentences, first pass in the page | 76/78 (the other two: my harness did not see the redraw; both showed the right "Counts match" text) |
| those 2 + 20 new sentences (both / the N enemies / right after / mixed ...) after the parser fixes | 22/22 |
| same sentences on the Python path (2 seeds) | 156/156; batch 2: 97/97 after the fixes |
| 80 fresh random fully specific sentences after all changes | 80/80 |
Parser fixes this round (all found by these sentences): visible typo correction (TYPO notice), "pipes 3 and enemies 2" (amounts were swapped), "4 pipes: 2 coins ..." (colon list), "a dozen" = 12, "before each of the first three pipes", "both coins before ...", "the 2 enemies go right after ...".
