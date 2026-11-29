"""The independent judge of scripts/eval_exact_counts.py / eval_positions.py must agree with what a person sees (and with doc 22's pipe definition)."""
import sys

import numpy as np
import pytest

from conftest import ROOT
from text2mario.data import tiles as T

sys.path.insert(0, str(ROOT / "scripts"))
import eval_exact_counts as E  # noqa: E402
import eval_positions as P  # noqa: E402


def blank(w=40):
    g = np.zeros((16, w), np.uint8)
    g[15] = T.GROUND
    return g


def pipe(g, c, top=10, bottom=14, double=False):
    g[top, c], g[top, c + 1] = T.PIPE_TL, T.PIPE_TR
    g[top + 1:bottom + 1, c], g[top + 1:bottom + 1, c + 1] = T.PIPE_BL, T.PIPE_BR
    if double:                                              # a second lip in the middle of the same tall pipe
        g[top + 2, c], g[top + 2, c + 1] = T.PIPE_TL, T.PIPE_TR


def test_normal_adjacent_and_double_lip_pipes():
    g = blank()
    pipe(g, 4)
    pipe(g, 10)
    pipe(g, 12)                                             # side by side with the previous one: a separate pipe
    pipe(g, 20, double=True)                                # a tall pipe with two lips is ONE pipe
    assert E.pipe_runs(g) == [4, 10, 12, 20]
    assert E.count_visible(g)["pipes"] == 4 and E.count_visible(g)["pipes_lips"] == 5


def test_body_only_pieces_and_lone_halves_are_fragments_not_pipes():
    g = blank()
    pipe(g, 4)
    g[14, 10], g[15, 10], g[15, 11] = T.PIPE_TL, T.PIPE_BL, T.PIPE_BR     # a lone '<' above a body piece buried in the floor
    g[11, 20] = T.PIPE_TR                                                # a stray right half
    g[12:15, 30], g[12:15, 31] = T.PIPE_BL, T.PIPE_BR                    # a body with no lip at all
    assert E.pipe_runs(g) == [4]


def test_hanging_pipe_needs_a_ceiling_to_hang_from():
    g = blank()
    g[0:4, 6], g[0:4, 7] = T.PIPE_BL, T.PIPE_BR
    g[3, 6], g[3, 7] = T.PIPE_TL, T.PIPE_TR                              # lip at the bottom, body up to row 0: valid hanging pipe
    h = blank()
    h[5:9, 6], h[5:9, 7] = T.PIPE_BL, T.PIPE_BR
    h[8, 6], h[8, 7] = T.PIPE_TL, T.PIPE_TR                              # same shape floating in the sky: not a pipe
    assert E.pipe_runs(g) == [6] and E.pipe_runs(h) == []


def test_slots_put_an_enemy_over_a_pipe_in_neither_side():
    g = blank(60)
    for c in (10, 24, 40):
        pipe(g, c)
    for c in (3, 17, 43, 52):
        g[14, c] = T.ENEMY_ID
    g[9, 24] = T.ENEMY_ID                                                # standing on the second pipe
    s = P.slots(g)
    assert s["slots"] == [1, 1, 0, 2] and s["over"] == 1 and s["pipes"] == 3
    assert P.judge(g, dict(pipes=3, enemies=5, before=1, after=2, exhaustive=True))["all"] is False     # the enemy over a pipe is not accounted for
    assert P.judge(g, dict(pipes=3, enemies=5))["all"] is True                                            # plain counts do not care where it stands
