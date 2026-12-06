"""Regression tests for the strict-grader findings of 6 Dec 2026 (bricks, lost numbers, dropped words, plain 'before the pipe', upside-down pipes)."""
import numpy as np
import pytest

from text2mario.data import tiles as T
from text2mario.generate import adherence as A
from text2mario.text import normalizer as N
from text2mario.text import positional as P


def _grid(bumps=(), bricks=()):
    g = np.zeros((16, 40), int)
    g[15, :] = T.GROUND
    for c in bumps:
        g[13, c] = T.GROUND                       # a one-tile ground bump above the floor
    for r, c in bricks:
        g[r, c] = T.BREAKABLE
    return g


def test_ground_bumps_are_not_bricks():
    g = _grid(bumps=(3, 9, 15, 21, 27))
    assert A.anchors(g)["loose block"] == []


def test_real_bricks_are_counted_one_per_tile():
    g = _grid(bumps=(3, 9), bricks=((9, 5), (9, 12), (9, 20)))
    assert A.anchors(g)["loose block"] == [5, 12, 20]


@pytest.mark.parametrize("text,topic,n,word", [
    ("3 flying enemies", "enemy", 3, "flying"), ("4 giant pipes", "pipe", 4, "giant"),
    ("4 vertical pipes", "pipe", 4, "vertical"), ("3 moving platforms", "platform", 3, "moving")])
def test_number_survives_an_unknown_adjective_and_the_word_is_reported(text, topic, n, word):
    norm = N.normalize(text)
    assert norm.scenes[0].want[topic] == [n, n]
    assert word in " ".join(norm.warnings)                 # shown to the user as not understood


@pytest.mark.parametrize("text,word", [("3 big pipes", "big"), ("a red pipe", "red"), ("a long level with 2 pipes", "long"), ("a short level with 2 pipes", "short")])
def test_colour_and_size_words_are_reported_not_dropped_silently(text, word):
    assert f"UNKNOWN_WORDS:{word}" in N.normalize(text).warnings


def test_tower_is_still_tall_without_a_notice():
    assert not any(w.startswith("UNKNOWN_WORDS") for w in N.normalize("a tall tower and 2 coins").warnings)


@pytest.mark.parametrize("text", ["coins in the first half", "three pipes or four", "the first half has coins and the second half has enemies"])
def test_unsupported_shapes_are_refused(text):
    with pytest.raises(ValueError):
        A.check_feasible(N.normalize(text), 80)


def test_difficulty_words_are_not_a_silent_green_banner():
    from text2mario.app.service import unfollowed_notes
    assert unfollowed_notes(N.normalize("a very hard level with 2 pipes"))


@pytest.mark.parametrize("text,order", [
    ("one pipe with 3 coins before it", ["coin", "pipe"]), ("1 pipe, 2 enemies after the pipe", ["pipe", "enemy"]),
    ("2 pipes and 3 coins before the pipes", ["coin", "pipe"]),
    ("3 pipes, no enemies between the first and second pipe, 2 enemies after the last pipe", ["pipe", "enemy"])])
def test_plain_before_after_sentences_become_ordered_scenes(text, order):
    norm = N.normalize(text)
    A.check_feasible(norm, 80)
    assert [next(iter(sc.want)) for sc in norm.scenes] == order


def test_upside_down_pipe_is_refused_at_once():
    with pytest.raises(ValueError, match="Upside-down"):
        A.check_feasible(N.normalize("2 upside down pipes"), 48)
