# Random exact-specification stress (rand60)

sentences 60; refused with a sentence 0; judged 60; **exact on the player-visible level: 55/60** (95% CI 0.819-0.964)
app said met: 51; of those, judge disagrees: 0

## Misses

- `3 pipes, 3 coins, 3 enemies, 2 cannons, 3 enemies in front of the first pipe, 1 coin between pipe 1 and pipe 2, 2 cannons between pipes 1 and 2 and 2 coins between the 2nd and 3rd pipe` width 112 app=unmet failed=['coin']
- `6 pipes, 3 coins, 2 cannons, 1 cannon before the 1st pipe, 2 coins before the first pipe, 1 cannon between pipes 1 and 2 and 1 coin between pipe 4 and pipe 5` width 112 app=unmet failed=['pipes', 'coin', 'enemy', 'cannon']
- `6 pipes, 3 cannons, 4 enemies, 1 cannon in front of the first pipe, 2 cannons between the fourth and fifth pipe, 2 enemies between the first and second pipe and 2 enemies after the last pipe` width 112 app=unmet failed=['pipes', 'coin', 'enemy', 'cannon']
- `5 pipes, 5 coins, 3 enemies, 3 enemies before pipe 1, 2 coins between pipe 3 and pipe 4 and 3 coins between pipes 2 and 3` width 112 app=unmet failed=['enemy']
- `4 pipes, 5 enemies, 5 cannons, 3 enemies in front of the first pipe, 2 cannons between pipe 1 and pipe 2, 2 enemies between pipes 1 and 2 and 3 cannons between the second and the third pipes` width 112 app=unmet failed=['pipes', 'coin', 'enemy', 'cannon']
