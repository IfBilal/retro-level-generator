"""Multi-tile sanitizer (ledger G4): DETECT broken pipes / cannons on the raw grid; optional repair for DISPLAY only.

Explain-me:
  What: counts broken pipe components and broken cannon cells (the same detector as the metrics), and can produce a
        repaired copy for display: broken pipes and orphan cannon cells are removed (replaced by sky).
        The raw grid is never modified; all metrics use the raw grid (CLAUDE.md rule 8).
  In/Out: detect(grid) -> dict(counts);  repair(grid) -> (new grid, n_removed_cells).
  Previous: generate/full_level.py.  Next: render/schema.py (sanitizer block of the level JSON).
"""
from __future__ import annotations

import numpy as np

from text2mario.captions.detector import detect as detect_phrases
from text2mario.data import tiles as T


def detect(grid: np.ndarray) -> dict:
    d = {x.topic: x.count for x in detect_phrases(np.asarray(grid))}
    return {"broken_pipes": int(d.get("broken pipe", 0)), "broken_cannons": int(d.get("broken cannon", 0))}


def repair(grid: np.ndarray):
    """Display-time repair: delete every cell of every component the detector classifies as a broken pipe or broken cannon,
    repeating until none is left (removing one structure can expose another).  The input grid is never modified."""
    g = np.asarray(grid).copy()
    removed = 0
    for _ in range(12):
        bad = [x for x in detect_phrases(g) if x.topic in ("broken pipe", "broken cannon")]
        if not bad:
            break
        for x in bad:
            for (r, c) in x.cells:
                if g[r, c] != T.SKY:
                    g[r, c] = T.SKY
                    removed += 1
    removed += _remove_orphan_halves(g)                 # a lone half pipe (no partner column) left in the floor is not a pipe either: the player must not see it
    return g, removed


def _remove_orphan_halves(g: np.ndarray) -> int:
    """Delete pipe tiles whose horizontal partner is missing (left half without a right half next to it, or the reverse).  Edited in place; returns the cell count.
    Tiles on the very first / last column are kept: the window cut can legitimately slice a pipe there."""
    left, right = (T.PIPE_TL, T.PIPE_BL), (T.PIPE_TR, T.PIPE_BR)
    h, w = g.shape
    n = 0
    for r in range(h):
        for c in range(1, w - 1):
            v = int(g[r, c])
            if v in left and int(g[r, c + 1]) not in right:
                g[r, c] = T.SKY
                n += 1
            elif v in right and int(g[r, c - 1]) not in left:
                g[r, c] = T.SKY
                n += 1
    return n


def show_question_blocks(display: np.ndarray):
    """Display-only: draw every question block as a '?' block.  The training data holds mostly the USED variant (about 4 : 1) and the caption word 'question block'
    covers both, so the model draws '?' blocks rarely; a player who asked for N question blocks must SEE N '?' blocks.  Returns (grid copy, cells recoloured).
    The raw grid is never touched and the count that was verified is the same (both tiles count as question blocks)."""
    g = np.asarray(display).copy()
    used = g == T.QEMPTY
    g[used] = T.QBLOCK
    return g, int(used.sum())
