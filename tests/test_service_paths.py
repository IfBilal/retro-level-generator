"""LevelService checkpoint discovery and refusal paths (no model needed): every branch of default_ckpt, the missing-model error, invalid inputs."""
import json

import pytest

from text2mario.app import service as S


def fake_root(tmp_path, monkeypatch, *, bundle=False, ckpt_json=None, frozen=None, env=None):
    monkeypatch.setattr(S, "ROOT", tmp_path)
    monkeypatch.delenv("T2M_CKPT", raising=False)
    if env:
        monkeypatch.setenv("T2M_CKPT", env)
    (tmp_path / "app/model").mkdir(parents=True)
    if bundle:
        (tmp_path / "app/model/t2m_ema.safetensors").write_bytes(b"x")
    if ckpt_json:
        (tmp_path / "app/model/ckpt.json").write_text(json.dumps({"path": ckpt_json}))
    if frozen:
        (tmp_path / "FROZEN.json").write_text(json.dumps({"checkpoint": frozen}))


def test_default_ckpt_prefers_env_then_bundle_then_ckpt_json_then_frozen_then_none(tmp_path, monkeypatch):
    fake_root(tmp_path, monkeypatch, bundle=True, ckpt_json="runs/a.pt", frozen="runs/b.pt", env="/somewhere/c.pt")
    assert str(S.default_ckpt()).replace("\\", "/").endswith("/somewhere/c.pt")
    monkeypatch.delenv("T2M_CKPT")
    assert S.default_ckpt() == tmp_path / "app/model"                                  # the exported bundle wins over ckpt.json and FROZEN
    (tmp_path / "app/model/t2m_ema.safetensors").unlink()
    assert S.default_ckpt() == tmp_path / "runs/a.pt"
    (tmp_path / "app/model/ckpt.json").unlink()
    assert S.default_ckpt() == tmp_path / "runs/b.pt"
    (tmp_path / "FROZEN.json").unlink()
    assert S.default_ckpt() is None


def test_missing_model_is_a_clear_error_not_a_crash(tmp_path, monkeypatch):
    fake_root(tmp_path, monkeypatch)
    with pytest.raises(FileNotFoundError, match="no model checkpoint"):
        S.LevelService()
    with pytest.raises(FileNotFoundError):
        S.LevelService(tmp_path / "does_not_exist.pt")


def test_run_refuses_bad_inputs_before_touching_the_model():
    svc = S.LevelService.__new__(S.LevelService)                                       # no model loaded: validation must come first
    svc.device, svc.profile = "cpu", "local"
    for text, seed, w, width in (("", 1, 7.5, 48), ("one pipe", -1, 7.5, 48), ("one pipe", 1, 99.0, 48), ("one pipe", 1, 7.5, 50), (None, 1, 7.5, 48),
                                 ("-3 pipes", 1, 7.5, 48), ("one pipe", True, 7.5, 48)):
        with pytest.raises(ValueError):
            svc.run(text, seed=seed, w=w, width=width)


@pytest.mark.parametrize("seed,ok", [(0, True), (2**53 - 1, True), (2**53, False), (-1, False), (1.5, False), (True, False), ("7", False)])
def test_validate_settings_seed_boundaries(seed, ok):
    assert S.validate_settings(seed, 7.5, 48)[0] is ok


@pytest.mark.parametrize("w,ok", [(1.0, True), (10.0, True), (0.99, False), (10.01, False), (True, False), ("5", False)])
def test_validate_settings_cfg_boundaries(w, ok):
    assert S.validate_settings(5, w, 48)[0] is ok


@pytest.mark.parametrize("text,ok", [("a" * 400, True), ("a" * 401, False), ("  one pipe  ", True), ("one\npipe", True), ("one\x00pipe", False), ("\t", False),
                                     ("5-6 coins", False), ("- 3 pipes", False), ("one pipe -2", False)])
def test_validate_prompt_boundaries(text, ok):
    assert S.validate_prompt(text)[0] is ok


@pytest.mark.parametrize("device,profile,explicit,expected", [("cpu", "local", None, 90.0), ("cuda", "local", None, None), ("cuda", "cloud", None, 90.0),
                                                              ("cpu", "cloud", None, 90.0), ("cpu", "local", 7.0, 7.0), ("cuda", "local", 3.0, 3.0)])
def test_time_guard_applies_on_the_cloud_profile_and_on_any_machine_without_a_gpu(monkeypatch, device, profile, explicit, expected):
    """Streamlit Community Cloud is CPU-only and T2M_PROFILE may not be set in its settings: a CPU server must still stop a hard search at 45 s."""
    seen = {}

    def spy(bundle, text, **kw):
        seen["tb"] = kw["time_budget_s"]
        raise RuntimeError("stop here")

    monkeypatch.setattr(S, "generate", spy)
    svc = S.LevelService.__new__(S.LevelService)
    svc.device, svc.profile, svc.bundle = device, profile, None
    with pytest.raises(RuntimeError, match="stop here"):
        svc.run("one pipe", seed=1, w=7.5, width=48, fast=True, time_budget_s=explicit)
    assert seen["tb"] == expected


def test_clamped_caption_is_not_reported_when_the_exact_number_is_enforced():
    """Browser audit: '5 pipes' showed 'NOT everything you wrote was applied: several became a few' although 5 pipes were planned and delivered."""
    from text2mario.app.service import unfollowed_notes
    from text2mario.text.normalizer import normalize
    assert unfollowed_notes(normalize("5 pipes and 4 enemies")) == []
    assert unfollowed_notes(normalize("ten coins")) == []
    vague = unfollowed_notes(normalize("lots of enemies"))                                   # a vague amount really is approximated
    assert any("enemy" in v for v in vague)


def test_unknown_words_notice_has_no_stray_code_text():
    """Browser audit: the banner ended '... were ignored: img, src. unknown words' (the bare code leaked as text)."""
    from text2mario.app.service import explain_warning, unfollowed_notes
    from text2mario.text.normalizer import normalize
    notes = unfollowed_notes(normalize("<img src=x> <b>two</b> pipes"))
    assert notes and all("unknown words" not in n.lower() for n in notes)
    assert explain_warning("UNKNOWN_WORDS") == "" and "img" in " ".join(notes)


def test_auto_widen_picks_the_smallest_width_that_has_room_and_says_so():
    """Browser audit: '5 pipes and 4 enemies, the first enemy before ...' at the default width 48 was refused; the user had to find the width slider."""
    from text2mario.app.service import LevelService
    t = "5 pipes and 4 enemies, the first enemy before the first pipe and the second enemy after the last pipe"
    assert LevelService.fit_width(t, 48) == (80, "Your sentence needs more room than 48 columns, so the level was made 80 columns wide.")
    assert LevelService.fit_width(t, 80) == (80, None) and LevelService.fit_width("two pipes", 48) == (48, None)
    w, note = LevelService.fit_width("7 pipes", 16)
    assert w == 80 and "80" in note                                   # capacity: 2 pipes per 16 columns -> width 48 holds 6, width 80 holds 10
    with pytest.raises(ValueError):                                   # nothing helps: 500 pipes do not fit in any offered width
        LevelService.fit_width("500 pipes", 48)
    with pytest.raises(ValueError):                                   # a refusal that is not about room is never 'fixed' by widening
        LevelService.fit_width("3 pipes and no pipes", 48)


def test_position_contradiction_is_shown_as_the_plain_sentence():
    from text2mario.app.service import explain_warning
    assert explain_warning("CONTRADICTION_POSITION:2 coins are placed between the pipes but 3 in total: say where the other 1 go.") == "2 coins are placed between the pipes but 3 in total: say where the other 1 go."
