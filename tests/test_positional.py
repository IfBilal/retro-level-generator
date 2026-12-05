"""Exact positions from words (text/positional.py): before the first / after the last / between become ordered scenes, checked per region."""
import pytest
from conftest import ROOT

from text2mario.generate import adherence as A
from text2mario.generate import full_level as FL
from text2mario.text.normalizer import normalize


def scenes(t):
    return [(sorted(s.want.items()), s.forbid) for s in normalize(t).scenes]


def test_user_example_becomes_enemy_pipe_enemy():
    for t in ("put 3 pipes and 5 enemies, 3 enemies before the first pipe and the last 2 enemies after the last pipe",
              "3 pipes and 5 enemies, 3 before the first pipe and 2 after the last pipe",
              "5 enemies, 3 before the first pipe and 2 after the last pipe, 3 pipes"):
        n = normalize(t)
        assert [s.want for s in n.scenes] == [{"enemy": [3, 3]}, {"pipe": [3, 3]}, {"enemy": [2, 2]}], t
        assert "POSITION_PLANNED" in n.warnings and "POSITION_NOT_PLANNED" not in n.warnings
        A.check_feasible(n, 80)                                      # at 48 the first part would get one window for 3 enemies: refused (the app widens)


def test_synonyms_survive():
    n = normalize("3 tubes and 3 goombas, 2 goombas before the first tube and 1 after the last tube")
    assert [s.want for s in n.scenes] == [{"enemy": [2, 2]}, {"pipe": [3, 3]}, {"enemy": [1, 1]}]


def test_middle_remainder_is_reported_not_hidden():
    n = normalize("3 pipes and 6 enemies, 2 before the first pipe and 2 after the last pipe")
    assert "POSITION_MIDDLE" in n.warnings
    assert n.scenes[1].want == {"pipe": [3, 3], "enemy": [2, 2]}


def test_between_two_pipes():
    for t in ("two pipes, 4 enemies between them", "2 pipes and 4 enemies between the pipes"):
        assert [s.want for s in normalize(t).scenes] == [{"pipe": [1, 1]}, {"enemy": [4, 4]}, {"pipe": [1, 1]}], t


@pytest.mark.parametrize("t", [
    "5 enemies, 3 before the first pipe and 3 after the last pipe, 1 pipe",         # 6 > 5
    "3 enemies before the first pipe",                                              # how many pipes?
    "3 pipes, 2 enemies between the pipes",                                         # between needs exactly two
    "two pipes and 6 enemies, 4 between them",                                      # the other 2 have no place
    "3 pipes, 2 enemies before the first pipe and 1 coin between the pipes",        # before/after and between together
    "3 pipes and several enemies, 2 enemies before the first pipe",                 # vague total
])
def test_impossible_or_unclear_is_refused_with_a_sentence(t):
    with pytest.raises(ValueError):
        A.check_feasible(normalize(t), 48)


def test_each_is_understood_and_never_adds_a_pipe():
    """'1 enemy before each pipe' is now a supported sentence: one enemy in front of every pipe.  It must never turn 3 pipes into 4."""
    n = normalize("exactly 3 pipes with 1 enemy before each pipe")
    assert [s.want for s in n.scenes] == [{"enemy": [1, 1]}, {"pipe": [1, 1]}, {"enemy": [1, 1]}, {"pipe": [1, 1]}, {"enemy": [1, 1]}, {"pipe": [1, 1]}]
    assert "POSITION_PLANNED" in n.warnings and not any(w.startswith("UNSUPPORTED_PHRASE") for w in n.warnings)
    A.check_feasible(n, 80)
    with pytest.raises(ValueError):
        A.check_feasible(n, 48)                      # six parts do not fit in the five windows of a 48-column level: said, not guessed


def test_part_that_cannot_fit_in_its_columns_is_refused():
    n = normalize("5 pipes and 5 enemies, 2 enemies before the first pipe and 3 after the last pipe")
    with pytest.raises(ValueError):
        A.check_feasible(n, 48)                          # 5 pipes need 40 columns, the middle part gets at most 32


def test_window_allocation_gives_the_pipes_room():
    n = normalize("3 pipes and 5 enemies, 3 before the first pipe and 2 after the last pipe")
    so = FL.scene_for_windows([s.caption for s in n.scenes], 5, A.scene_weights(n))
    assert so == [0, 1, 1, 1, 2]
    assert A.allocate_windows([8, 8], 2) == [1, 1] and sum(A.allocate_windows([12, 24, 8], 9)) == 9
    assert FL.scene_for_windows(["a", "b"], 4) == [0, 0, 1, 1]            # sentences without positions keep the even split


def _grid(width=48):
    import numpy as np
    return np.zeros((16, width), dtype=np.uint8)


def test_regions_prove_the_order():
    """The scene regions are what makes 'before the first pipe' true: pipes are forbidden in the enemy scenes."""
    n = normalize("3 pipes and 5 enemies, 3 before the first pipe and 2 after the last pipe")
    f = A.scene_forbids(n)
    assert "pipe" in f[0] and "pipe" in f[2] and "enemy" in f[1]


# ---------------------------------------------------------------- whole pipeline with a stand-in sampler (no model)
def _noisy_sampler(rng_seed_offset=0):
    """A fake model: reads the caption like the real one is trained to (counts per 16-column window, loosely) and draws that many objects at random
    columns, wrong about 1 time in 3 (the frozen model is ~55% exact for one pipe).  Lets us test planner + regions + resampling end to end."""
    import numpy as np

    from text2mario.data import tiles as T
    word = {"one": 1, "two": 2, "a few": 3}

    def draw(bundle, caption, w, steps, r, gen_seed, known_cols, device):
        rng = np.random.default_rng(gen_seed + rng_seed_offset)
        g = np.zeros((16, 16), np.uint8)
        g[15, :] = T.GROUND
        if known_cols is not None:
            g[:, :known_cols.shape[1]] = known_cols
        lo = 0 if known_cols is None else known_cols.shape[1]
        for ph in [p.strip() for p in caption.split(".") if p.strip()]:
            n = next((v for k, v in word.items() if ph.startswith(k + " ")), 0)
            n += int(rng.integers(-1, 2)) if rng.random() < 0.33 else 0
            for _ in range(max(0, n)):
                if "pipe" in ph:
                    c = int(rng.integers(max(lo, 0), 14))
                    g[11, c], g[11, c + 1] = T.PIPE_TL, T.PIPE_TR
                    g[12:15, c], g[12:15, c + 1] = T.PIPE_BL, T.PIPE_BR
                elif "enem" in ph:
                    g[14, int(rng.integers(lo, 16))] = T.ENEMY_ID
        return g

    return draw


def test_whole_pipeline_gets_before_and_after_right_with_a_noisy_sampler(monkeypatch, batch_via_single):
    import numpy as np

    import importlib.util

    spec = importlib.util.spec_from_file_location("audit_positional", ROOT / "scripts" / "audit_positional.py")
    ap = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ap)
    monkeypatch.setattr(FL, "sample_window", _noisy_sampler())
    ok = 0
    for seed in range(1, 9):
        lvl = FL.generate(None, "3 pipes and 5 enemies, 3 before the first pipe and 2 after the last pipe", seed=seed, width=80, device="cpu")
        g = np.asarray(lvl["raw_grid"])[:, 3:3 + 80]
        verdict = ap.judge(g, ap.CASES["short_form"])
        if lvl["verification"]["adherence"]["status"] == "met":      # the app says met  =>  the independent judge must agree (no 'met on paper')
            assert verdict["ok"], (seed, verdict)
            ok += 1
    assert ok >= 6, "the resampling loop should satisfy the sentence for a good share of seeds even with a sloppy sampler"


@pytest.mark.parametrize("t", [
    "Put 3 PIPES and 5 Enemies. 3 enemies BEFORE the first pipe and 2 enemies AFTER the last pipe!",
    "3 pipes with 5 enemies: 3 before the first pipe, 2 after the last",                         # reference noun omitted (was silently dropped)
    "I want 3 pipes. Place 3 enemies before the first pipe. Place 2 enemies after the last pipe.",
    "three pipes, three enemies before the first pipe, two enemies after the last pipe",
])
def test_phrasings_never_drop_a_part_silently(t):
    n = normalize(t)
    assert sum(sc.want.get("enemy", [0])[0] for sc in n.scenes) == 5 and sum(sc.want.get("pipe", [0])[0] for sc in n.scenes) == 3, t


def test_between_the_first_and_second_pipe():
    assert [s.want for s in normalize("4 pipes and 3 enemies between the first and the second pipe").scenes] == \
        [{"pipe": [1, 1]}, {"enemy": [3, 3]}, {"pipe": [3, 3]}]
    with pytest.raises(ValueError):
        A.check_feasible(normalize("2 enemies after the last"), 48)               # nothing to be after: a sentence, not a guess


# ---------------------------------------------------------------- the sentence styles added after the GPU audit (all / rest / ordinals / between + after)
def wants(t):
    return [s.want for s in normalize(t).scenes]


def test_all_the_enemies_keeps_the_total_instead_of_replacing_it():
    """Audit: 'make 4 enemies and 3 pipes, all the enemies after the last pipe' used to become 2 enemies (BARE_PLURAL_DEFAULT)."""
    for t in ("make 4 enemies and 3 pipes, all the enemies after the last pipe", "4 enemies and 3 pipes, every enemy after the last pipe",
              "3 pipes and 4 enemies, all of the enemies after the last pipe"):
        n = normalize(t)
        assert [s.want for s in n.scenes] == [{"pipe": [3, 3]}, {"enemy": [4, 4]}], t
        assert "POSITION_PLANNED" in n.warnings and "POSITION_NOT_PLANNED" not in n.warnings
    assert wants("3 pipes and 3 enemies, all enemies before the first pipe") == [{"enemy": [3, 3]}, {"pipe": [3, 3]}]


def test_the_rest_and_the_other_n():
    assert wants("4 pipes and 5 enemies, 2 enemies before the first pipe, the rest after the last pipe") == [{"enemy": [2, 2]}, {"pipe": [4, 4]}, {"enemy": [3, 3]}]
    assert wants("4 pipes and 5 enemies, 2 enemies before the first pipe and the other 3 after the last pipe") == [{"enemy": [2, 2]}, {"pipe": [4, 4]}, {"enemy": [3, 3]}]
    assert wants("5 enemies and 2 pipes, the rest before the first pipe, 1 enemy after the last pipe") == [{"enemy": [4, 4]}, {"pipe": [2, 2]}, {"enemy": [1, 1]}]


def test_ordinals_are_read_left_to_right():
    """'the first enemy before the first pipe, the second enemy after the last pipe': enemy 1 is leftmost, so enemies 2..total are all after the last pipe."""
    t = "5 pipes and 4 enemies, the first enemy before the first pipe and the second enemy after the last pipe"
    assert wants(t) == [{"enemy": [1, 1]}, {"pipe": [5, 5]}, {"enemy": [3, 3]}]
    assert wants("3 pipes and 2 enemies, the first enemy before the first pipe and the second enemy after the last pipe") == \
        [{"enemy": [1, 1]}, {"pipe": [3, 3]}, {"enemy": [1, 1]}]
    assert wants("3 pipes and 3 enemies, the first enemy after the last pipe") == [{"pipe": [3, 3]}, {"enemy": [3, 3]}]


def test_between_and_after_in_one_sentence():
    t = "4 pipes and 3 enemies, the first enemy between the first and second pipe and the other 2 enemies after the last pipe"
    assert wants(t) == [{"pipe": [1, 1]}, {"enemy": [1, 1]}, {"pipe": [3, 3]}, {"enemy": [2, 2]}]
    assert wants("4 pipes and 3 enemies, 1 enemy between the second and third pipe and 2 after the last pipe") == \
        [{"pipe": [2, 2]}, {"enemy": [1, 1]}, {"pipe": [2, 2]}, {"enemy": [2, 2]}]
    assert wants("3 pipes and 4 enemies, 2 enemies before the first pipe and 2 between the first and second pipe") == \
        [{"enemy": [2, 2]}, {"pipe": [1, 1]}, {"enemy": [2, 2]}, {"pipe": [2, 2]}]


@pytest.mark.parametrize("t", [
    "3 pipes and 4 enemies, the second enemy before the first pipe and the first enemy after the last pipe",   # numbered from the left: contradictory
    "3 pipes, all the enemies after the last pipe",                                                               # no total for 'all'
    "3 pipes, the rest after the last pipe",
    "3 pipes and 4 enemies, the third enemy between the first and second pipe",                                   # ordinal between: only 'the first' is defined
    "3 pipes and 4 enemies, 2 enemies before the first pipe and 3 after the last pipe",                           # 5 > 4
    "3 pipes and 6 enemies, 2 between the first and second pipe",                                                 # leftover next to a 'between'
])
def test_new_forms_refuse_what_they_cannot_place(t):
    with pytest.raises(ValueError):
        A.check_feasible(normalize(t), 80)


def test_every_new_form_is_checked_per_region_and_stays_feasible_at_80():
    for t in ("make 4 enemies and 3 pipes, all the enemies after the last pipe",
              "5 pipes and 4 enemies, the first enemy before the first pipe and the second enemy after the last pipe",
              "4 pipes and 3 enemies, the first enemy between the first and second pipe and the other 2 enemies after the last pipe"):
        n = normalize(t)
        A.check_feasible(n, 80)
        f = A.scene_forbids(n)                                                      # objects asked for only in one part are ruled out of the others
        assert all(("pipe" in f[i]) == (list(sc.want) == ["enemy"]) for i, sc in enumerate(n.scenes)), t


def test_an_enemy_standing_over_the_last_pipe_is_not_after_it():
    """GPU audit: the region border cut through the last pipe (cols 63-64) and an enemy on its right half (col 64) was counted as 'after the last pipe'."""
    import numpy as np

    from text2mario.data import tiles as T
    n = normalize("5 pipes and 4 enemies, 2 enemies before the first pipe and 2 after the last pipe")
    assert "POSITION_REF:pipe" in n.warnings
    scene_of = [0, 1, 1, 1, 1, 1, 1, 2, 2]                                   # regions: [0,16) [16,64) [64,80)
    assert A.region_bounds(scene_of, 80) == [(0, 16), (16, 64), (64, 80)]

    def level(enemy_cols):
        g = np.zeros((16, 80), np.uint8)
        g[15] = T.GROUND
        for c in (20, 28, 39, 52, 63):                                         # five pipes; the last one covers columns 63 and 64
            g[11, c], g[11, c + 1] = T.PIPE_TL, T.PIPE_TR
            g[12:15, c], g[12:15, c + 1] = T.PIPE_BL, T.PIPE_BR
        for c in enemy_cols:
            g[10 if c in (63, 64) else 14, c] = T.ENEMY_ID                      # an enemy over a pipe stands ON its lip (row 10 above the lip at row 11)
        return g
    ok = A.evaluate(level([3, 8, 70, 74]), n, scene_of, 80)
    assert ok["status"] == "met", ok["unmet"]
    bad = A.evaluate(level([3, 8, 64, 74]), n, scene_of, 80)                  # one 'after' enemy stands on the last pipe's right half
    assert bad["status"] == "unmet" and [(r["topic"], r["got"]) for r in bad["unmet"]] == [("enemy", 1)]


def test_a_prohibition_still_sees_an_enemy_standing_on_a_pipe():
    import numpy as np

    from text2mario.data import tiles as T
    n = normalize("3 pipes and 5 enemies, 3 before the first pipe and 2 after the last pipe")
    scene_of = [0, 1, 1, 1, 2]                                               # regions [0,16) [16,40) [40,48)
    g = np.zeros((16, 48), np.uint8)
    g[15] = T.GROUND
    for c in (17, 24, 31):
        g[11, c], g[11, c + 1] = T.PIPE_TL, T.PIPE_TR
        g[12:15, c], g[12:15, c + 1] = T.PIPE_BL, T.PIPE_BR
    for c in (2, 5, 9, 42, 44):
        g[14, c] = T.ENEMY_ID
    g[10, 25] = T.ENEMY_ID                                                   # an enemy on top of the middle pipe: forbidden in the pipe part
    r = A.evaluate(g, n, scene_of, 48)
    assert r["status"] == "unmet" and any(u["topic"] == "enemy" and u["hi"] == 0 and u["got"] == 1 for u in r["unmet"])


# ---------------------------------------------------------------- sentence styles found by reading 70 realistic sentences (silent misreadings)
def test_a_bare_repeat_never_resets_an_explicit_count():
    """'4 pipes and 3 enemies, enemies on the far left' used to give 2 enemies (the bare plural default replaced the 3)."""
    assert wants("4 pipes and 3 enemies, enemies on the far left") == [{"pipe": [4, 4], "enemy": [3, 3]}]
    assert wants("5 pipes and 4 enemies but the enemies should come after all the pipes") == [{"pipe": [5, 5]}, {"enemy": [4, 4]}]
    assert wants("4 pipes and 3 enemies, and 2 more enemies") == [{"pipe": [4, 4], "enemy": [5, 5]}]       # an explicit 'more' still ADDS (that is not a bare repeat)


def test_the_last_enemy():
    n = normalize("3 pipes and 3 enemies, the last enemy after the last pipe")      # only the rightmost enemy is placed; the other two go among the pipes, said so
    assert [s.want for s in n.scenes] == [{"pipe": [3, 3], "enemy": [2, 2]}, {"enemy": [1, 1]}] and "POSITION_MIDDLE" in n.warnings
    n = normalize("3 pipes and 3 enemies, the last enemy before the first pipe")                 # the rightmost enemy is before pipe 1: all three are
    assert [s.want for s in n.scenes] == [{"enemy": [3, 3]}, {"pipe": [3, 3]}]
    assert wants("put 3 pipes and 5 enemies, 3 enemies before the first pipe and the last two enemies after the last pipe")[-1] == {"enemy": [2, 2]}


@pytest.mark.parametrize("t,expect", [
    ("5 pipes and 4 enemies, 2 enemies in front of the first pipe and 2 behind the last pipe", [{"enemy": [2, 2]}, {"pipe": [5, 5]}, {"enemy": [2, 2]}]),
    ("5 pipes and 4 enemies, 2 enemies left of the first pipe and 2 right of the last pipe", [{"enemy": [2, 2]}, {"pipe": [5, 5]}, {"enemy": [2, 2]}]),
    ("5 pipes and 4 enemies, 2 enemies ahead of the first pipe and 2 past the last pipe", [{"enemy": [2, 2]}, {"pipe": [5, 5]}, {"enemy": [2, 2]}]),
    ("4 pipes and 3 enemies, 3 enemies after all the pipes", [{"pipe": [4, 4]}, {"enemy": [3, 3]}]),
    ("4 pipes and 3 enemies, 3 enemies before all the pipes", [{"enemy": [3, 3]}, {"pipe": [4, 4]}]),
    ("3 pipes, 2 enemies before the first and 1 after the last", [{"enemy": [2, 2]}, {"pipe": [3, 3]}, {"enemy": [1, 1]}]),
])
def test_position_synonyms_and_omitted_reference_noun(t, expect):
    assert wants(t) == expect, t


def test_each_pipe_and_between_each_pair():
    assert wants("3 pipes and 3 enemies, 1 enemy after each pipe") == [{"pipe": [1, 1]}, {"enemy": [1, 1]}, {"pipe": [1, 1]}, {"enemy": [1, 1]}, {"pipe": [1, 1]}, {"enemy": [1, 1]}]
    assert wants("4 pipes and 3 enemies, 1 enemy between each pair of pipes") == [{"pipe": [1, 1]}, {"enemy": [1, 1]}, {"pipe": [1, 1]}, {"enemy": [1, 1]}, {"pipe": [1, 1]}, {"enemy": [1, 1]}, {"pipe": [1, 1]}]
    with pytest.raises(ValueError):                                              # 2 per pipe x 3 pipes = 6 > the 4 enemies asked for
        A.check_feasible(normalize("3 pipes and 4 enemies, 2 enemies before each pipe"), 80)


@pytest.mark.parametrize("t", ["between 2 and 4 pipes", "more pipes than enemies", "between two and five coins"])
def test_ranges_and_comparisons_are_refused_not_guessed(t):
    n = normalize(t)
    assert any(w.startswith("UNSUPPORTED_PHRASE") for w in n.warnings), n.warnings
    with pytest.raises(ValueError):
        A.check_feasible(n, 80)


def test_filler_word_exactly_is_not_reported_as_unknown():
    n = normalize("I want exactly 4 pipes")
    assert not any(w.startswith("UNKNOWN_WORDS") for w in n.warnings) and n.scenes[0].want == {"pipe": [4, 4]}


def test_a_broken_pipe_fragment_is_not_counted_as_a_pipe():
    """GPU audit: 5 complete pipes + a lone '>' tile were judged as 6 pipes (unmet after the whole attempt budget) although the player sees exactly 5."""
    import numpy as np

    from text2mario.data import tiles as T
    n = normalize("5 pipes and 4 enemies")
    g = np.zeros((16, 80), np.uint8)
    g[15] = T.GROUND
    for c in (10, 24, 43, 60, 74):
        g[11, c], g[11, c + 1] = T.PIPE_TL, T.PIPE_TR
        g[12:15, c], g[12:15, c + 1] = T.PIPE_BL, T.PIPE_BR
    g[11, 30] = T.PIPE_TR                                              # a stray right half: a broken fragment
    for c in (15, 33, 50, 66):
        g[14, c] = T.ENEMY_ID
    r = A.evaluate(g, n, [0] * 9, 80)
    assert r["status"] == "met", r["unmet"]


def test_more_parts_than_any_level_can_hold_is_refused_not_merged():
    """Fuzz: 'five pipes and five enemies, one enemy after each pipe' = 10 parts; the old cap of 8 merged the last ones and lost an enemy without a word."""
    n = normalize("five pipes and five enemies, one enemy after each pipe")
    assert len(n.scenes) == 10 and "TOO_MANY_SCENES" not in n.warnings
    assert sum(sc.want.get("enemy", [0])[0] for sc in n.scenes) == 5
    A.check_feasible(n, 112)                                                        # 13 windows hold 10 parts
    with pytest.raises(ValueError):
        A.check_feasible(n, 80)                                                     # 9 windows do not: said, not guessed
    huge = normalize("7 pipes and 7 enemies, one enemy after each pipe")                # 14 parts > 13
    assert "TOO_MANY_SCENES" in huge.warnings
    with pytest.raises(ValueError):
        A.check_feasible(huge, 112)


def test_a_window_with_a_broken_fragment_is_a_worse_candidate_than_a_clean_one():
    """RCA: 25% of raw windows contain a pipe fragment; among equal-count candidates the clean one must win."""
    import numpy as np

    from text2mario.data import tiles as T
    n = normalize("one pipe")
    sc = n.scenes[0]
    clean = np.zeros((16, 16), np.uint8)
    clean[15] = T.GROUND
    clean[11, 10], clean[11, 11] = T.PIPE_TL, T.PIPE_TR
    clean[12:15, 10], clean[12:15, 11] = T.PIPE_BL, T.PIPE_BR
    dirty = clean.copy()
    dirty[11, 3] = T.PIPE_TR                                              # a stray right half: a broken fragment in the new columns
    plan = {"pipe": 1}
    assert A.window_miss(clean, 0, sc, plan, set()) == 0
    assert A.window_miss(dirty, 0, sc, plan, set()) == 1                  # window 0: every column is new, the fragment counts
    assert A.window_miss(dirty, 1, sc, plan, set()) == 0                  # window 1: column 3 belongs to the already accepted half: not this candidate's fault
    dirty_new = clean.copy()
    dirty_new[11, 13] = T.PIPE_TR                                         # a fragment in the NEW half of window 1
    assert A.window_miss(dirty_new, 1, sc, plan, set()) == 1


def test_between_the_first_two_and_the_last_two_pipes():
    assert wants("5 pipes and 2 enemies, 2 enemies between the last two pipes") == [{"pipe": [4, 4]}, {"enemy": [2, 2]}, {"pipe": [1, 1]}]
    assert wants("4 pipes and 3 enemies, 3 enemies between the first two pipes") == [{"pipe": [1, 1]}, {"enemy": [3, 3]}, {"pipe": [3, 3]}]
    assert wants("2 pipes and 1 enemy, 1 enemy between the last two pipes") == [{"pipe": [1, 1]}, {"enemy": [1, 1]}, {"pipe": [1, 1]}]
    with pytest.raises(ValueError):
        A.check_feasible(normalize("1 pipe and 2 enemies, 2 enemies between the last two pipes"), 80)       # one pipe has no neighbour


def test_all_the_x_between_the_pipes():
    assert wants("4 coins and 2 pipes, all the coins between the pipes") == [{"pipe": [1, 1]}, {"coin": [4, 4]}, {"pipe": [1, 1]}]
    assert wants("5 enemies and 4 pipes, all the enemies between the first and second pipe") == [{"pipe": [1, 1]}, {"enemy": [5, 5]}, {"pipe": [3, 3]}]
    with pytest.raises(ValueError):
        A.check_feasible(normalize("2 pipes, all the coins between the pipes"), 80)            # 'all' of how many coins?


def test_before_and_after_any_numbered_pipe():
    """'Minute details': 2 enemies before the third pipe = in the gap directly in front of pipe 3 (between pipe 2 and 3)."""
    n = normalize("4 pipes and 2 enemies, 2 enemies before the third pipe")
    assert [s.want for s in n.scenes] == [{"pipe": [2, 2]}, {"enemy": [2, 2]}, {"pipe": [2, 2]}] and "POSITION_ADJACENT" in n.warnings
    n = normalize("4 pipes and 3 coins, 3 coins after the first pipe")
    assert [s.want for s in n.scenes] == [{"pipe": [1, 1]}, {"coin": [3, 3]}, {"pipe": [3, 3]}] and "POSITION_ADJACENT" in n.warnings
    n = normalize("3 pipes and 1 cannon, 1 cannon before the last pipe")
    assert [s.want for s in n.scenes] == [{"pipe": [2, 2]}, {"cannon": [1, 1]}, {"pipe": [1, 1]}]
    n = normalize("3 pipes and 2 enemies, 2 enemies before the first pipe")                  # the unambiguous ends carry no 'adjacent' notice
    assert "POSITION_ADJACENT" not in n.warnings
    with pytest.raises(ValueError):
        A.check_feasible(normalize("3 pipes and 2 enemies, 2 enemies before the fourth pipe"), 80)
    with pytest.raises(ValueError):                                                          # numbered enemies keep their strict meaning
        A.check_feasible(normalize("4 pipes and 3 enemies, the second enemy before the third pipe"), 80)


def test_mixed_objects_in_different_places():
    """The user's own example style: some coins before a pipe, some after, some enemies before, some after."""
    t = "3 pipes, 4 coins and 4 enemies, 2 coins before the first pipe, 2 coins after the last pipe, 1 enemy before the first pipe and 3 enemies after the last pipe"
    n = normalize(t)
    assert [s.want for s in n.scenes] == [{"coin": [2, 2], "enemy": [1, 1]}, {"pipe": [3, 3]}, {"coin": [2, 2], "enemy": [3, 3]}], n.warnings
    A.check_feasible(n, 80)                                       # measured on the GPU: 8/8 exact at 80 (a window may be asked for 2 coins / 2 enemies when a part is short of windows)
    A.check_feasible(n, 112)


def test_a_single_interior_cut_puts_the_rest_on_the_other_side():
    n = normalize("three pipes and 5 enemies, 2 enemies before the third pipe")
    assert [s.want for s in n.scenes] == [{"pipe": [2, 2]}, {"enemy": [2, 2]}, {"pipe": [1, 1]}, {"enemy": [3, 3]}] and "POSITION_REST" in n.warnings
    A.check_feasible(n, 80)
    n = normalize("4 pipes and 5 coins, 2 coins after the second pipe")                    # after pipe 2: the other 3 are in front of it
    assert [s.want for s in n.scenes] == [{"pipe": [1, 1]}, {"coin": [3, 3]}, {"pipe": [1, 1]}, {"coin": [2, 2]}, {"pipe": [2, 2]}]
    with pytest.raises(ValueError):                                                       # a 'between' leftover still has no defined place
        A.check_feasible(normalize("3 pipes and 6 enemies, 2 between the first and second pipe"), 80)


def test_only_described_rules_out_every_unmentioned_kind_and_verifies_it():
    import numpy as np

    from text2mario.data import tiles as T
    n = normalize("2 pipes and 1 enemy")
    extras = A.add_extras(n)
    assert "platform" in extras and "coin" in extras and "pipe" not in extras and "enemy" not in extras
    g = np.zeros((16, 48), np.uint8)
    g[15] = T.GROUND
    for c in (10, 30):
        g[11, c], g[11, c + 1] = T.PIPE_TL, T.PIPE_TR
        g[12:15, c], g[12:15, c + 1] = T.PIPE_BL, T.PIPE_BR
    g[14, 20] = T.ENEMY_ID
    assert A.evaluate(g, n, [0] * 5, 48)["status"] == "met"
    g[8, 36:40] = T.BREAKABLE                                                 # a platform nobody asked for
    r = A.evaluate(g, n, [0] * 5, 48)
    assert r["status"] == "unmet" and [(u["topic"], u["got"], u["implicit"]) for u in r["unmet"]] == [("platform", 1, True)]
    n2 = normalize("a coin line and 2 pipes")
    assert "coin" not in A.add_extras(n2) and "coin line" not in A.add_extras(n2)           # a coin line implies coins: not an extra


def test_repair_removes_a_lone_half_pipe_sunk_in_the_floor():
    import numpy as np

    from text2mario.data import tiles as T
    from text2mario.generate import sanitizer
    g = np.zeros((16, 48), np.uint8)
    g[15] = T.GROUND
    g[14, 23], g[15, 23] = T.PIPE_TL, T.PIPE_BL                 # left halves only, no right half
    g[11, 10], g[11, 11] = T.PIPE_TL, T.PIPE_TR                 # a real pipe next to it stays
    g[12:15, 10], g[12:15, 11] = T.PIPE_BL, T.PIPE_BR
    fixed, n = sanitizer.repair(g)
    assert n >= 2 and fixed[14, 23] == T.SKY and fixed[11, 10] == T.PIPE_TL and fixed[14, 11] == T.PIPE_BR


def test_a_gap_request_does_not_repeat_the_gap_phrase_in_every_window():
    """Regression (GPU): '2 gaps' asked every window for 'floor with two gaps' and the level had 7."""
    import numpy as np
    n = normalize("2 gaps")
    sc = n.scenes[0]
    cap, plan = A.plan_caption(sc, sc.caption, 1, 2, 4, np.zeros((16, 16), np.uint8), 0)[:2]
    assert "gap" not in cap or plan.get("floor gap", 0) > 0
    cap0, plan0 = A.plan_caption(sc, sc.caption, 1, 0, 4, np.zeros((16, 16), np.uint8), 0)[:2]
    assert cap0.startswith("full floor") or "gap" in cap0 and plan0.get("floor gap", 0) > 0


def test_floor_row_fused_to_a_cannon_base_is_not_a_block_cluster():
    """GPU stress: with a two-row floor, a cannon support touching row 14 made the detector report an 'irregular block cluster' that burned the whole draw budget."""
    import numpy as np

    from text2mario.data import tiles as T
    from text2mario.generate.adherence import anchors
    g = np.zeros((16, 32), np.uint8)
    g[14:] = T.GROUND
    g[12, 7], g[13, 7] = T.CANNON_TOP, T.CANNON_SUP
    a = anchors(g)
    assert a["irregular block cluster"] == [] and a["rectangular block cluster"] == [] and len(a["cannon"]) == 1


def test_in_the_gap_between_and_first_and_last_pipe():
    n = normalize("4 pipes with 3 coins in the gap between pipe 1 and pipe 2 and 2 enemies in the gap between pipe 3 and pipe 4")
    assert [s.want for s in n.scenes] == [{"pipe": [1, 1]}, {"coin": [3, 3]}, {"pipe": [2, 2]}, {"enemy": [2, 2]}, {"pipe": [1, 1]}]   # 'gap' is NOT a floor gap here
    n = normalize("2 pipes, 2 enemies between the first pipe and the last pipe")
    assert [s.want for s in n.scenes] == [{"pipe": [1, 1]}, {"enemy": [2, 2]}, {"pipe": [1, 1]}]
    with pytest.raises(ValueError):                                                       # first..last of 3+ is not one gap: asked, never guessed
        A.check_feasible(normalize("3 pipes, 2 enemies between the first pipe and the last pipe"), 80)
    n = normalize("4 pipes and 2 enemies, 1 enemy in the space between the third and fourth pipe and 1 before the first pipe")
    assert [s.want for s in n.scenes] == [{"enemy": [1, 1]}, {"pipe": [3, 3]}, {"enemy": [1, 1]}, {"pipe": [1, 1]}]


def test_the_player_sees_every_question_block_as_a_question_block():
    """Root cause (GPU stress, data 4:1 used:'?'): the model draws question blocks mostly as the used variant.  The caption word covers both, so both are counted and the DISPLAY shows '?'."""
    import numpy as np

    from text2mario.data import tiles as T
    from text2mario.generate import sanitizer
    from text2mario.generate.adherence import anchors
    g = np.zeros((16, 32), np.uint8)
    g[15] = T.GROUND
    g[9, 5], g[9, 20] = T.QBLOCK, T.QEMPTY
    assert anchors(g)["question block"] == [5, 20]                            # raw: both count
    shown, _ = sanitizer.show_question_blocks(g)
    assert int((shown == T.QBLOCK).sum()) == 2 and int((shown == T.QEMPTY).sum()) == 0 and int((g == T.QEMPTY).sum()) == 1   # raw untouched


def test_teacher_wordings_both_the_n_and_right_after():
    n = normalize("3 pipes and 2 coins, both coins before the first pipe")
    assert [s.want for s in n.scenes] == [{"coin": [2, 2]}, {"pipe": [3, 3]}]
    n = normalize("4 pipes, and the 2 enemies go right after the last pipe")
    assert [s.want for s in n.scenes] == [{"pipe": [4, 4]}, {"enemy": [2, 2]}]
    n = normalize("2 pipes, both enemies between the pipes")
    assert [s.want for s in n.scenes] == [{"pipe": [1, 1]}, {"enemy": [2, 2]}, {"pipe": [1, 1]}]


@pytest.mark.parametrize("text", ["do not give me two pipes, give me three", "zero gaps and a couple dozen enemies", "a level without any floor",
                                  "not more than two pipes", "fewer than 3 pipes", "I hate pipes", "two enemies on top of a platform"])
def test_shapes_that_were_misread_under_a_green_banner_are_refused(text):
    with pytest.raises(ValueError):
        A.check_feasible(normalize(text), 112)


def test_pits_and_ceilings_are_not_contradicted_by_only_what_i_describe():
    n = normalize("mostly pits with two islands of ground, then a coin line")
    A.add_extras(n)
    assert "floor gap" not in n.scenes[0].extras
    n = normalize("an underground level: three platforms, then a cannon and two enemies")
    A.add_extras(n)
    assert all("irregular block cluster" not in sc.extras for sc in n.scenes)


def test_route_attempts_in_the_log_never_exceed_the_schema_limit(monkeypatch):
    """Regression: an example button crashed ('per-window attempts > 5') because count redraws and route redraws shared one counter."""
    import numpy as np

    from text2mario.generate import full_level as FL
    from text2mario.render import schema

    def no_floor(bundle, caption, w, steps, r, gen_seed, known_cols, device):
        g = np.zeros((16, 16), np.uint8)
        if known_cols is not None:
            g[:, : known_cols.shape[1]] = known_cols
        return g

    monkeypatch.setattr(FL, "sample_window", no_floor)
    monkeypatch.setattr(FL, "sample_window_batch", lambda b, c, w, st, r, sd, kc, dev, n: np.stack([no_floor(b, c, w, st, r, sd, kc, dev) for _ in range(n)]))
    for seed in range(6):
        lvl = FL.generate(None, "two pipes and three enemies", seed=seed, width=48, device="cpu")
        assert all(a["attempt"] <= 5 for a in lvl["verification"]["attempt_log"] if a["status"] != "adherence")
        schema.validate_level(lvl)
