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
        A.check_feasible(n, 48)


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


def test_each_is_still_refused_and_never_adds_a_pipe():
    n = normalize("exactly 3 pipes with 1 enemy before each pipe")
    assert n.scenes[0].want["pipe"] == [3, 3]
    with pytest.raises(ValueError):
        A.check_feasible(n, 48)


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
