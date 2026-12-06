"""LevelService: typed sentence -> checked level -> exports (doc 28 §7).

Explain-me:
  What: loads the EMA model once (cached by the caller), turns a prompt into a level with `generate_level`, and builds the
        downloadable artifacts (PNG, JSON, CSV, VGLC text, playable HTML).  Picks "fast mode" (25 DDIM steps, no resampling)
        automatically without CUDA, and a time budget on the cloud profile.
  In/Out: LevelService(ckpt).run(text, seed, w, width, fast) -> RunResult(level, timings, files);  preview(text) -> Normalized.
  Previous: generate/full_level.py.  Next: app/streamlit_app.py (UI) and scripts/make_showcase.py / bench_app.py.
  Try: T2M_PROFILE=cloud makes the service stop after the time budget and report 'time budget' in verification.reason.
"""
from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import torch

from text2mario.eval.generate import load_ema_conditional, load_exported
from text2mario.generate.full_level import generate
from text2mario.render.game_html import build_game_html
from text2mario.render.renderer import grid_to_csv, grid_to_vglc_text
from text2mario.render.schema import level_grid, to_png_bytes
from text2mario.text.normalizer import Normalized, normalize
from text2mario.utils import appcfg

ROOT = Path(__file__).resolve().parents[3]
_C = appcfg.load()                                              # configs/generate/app.yaml
FAST = dict(_C["modes"]["fast"])        # app default: seconds, not minutes (measured, reports/app/latency.json)
FULL = dict(_C["modes"]["full"])


@dataclass
class RunResult:
    level: dict
    seconds: dict = field(default_factory=dict)
    files: dict = field(default_factory=dict)
    notes: list = field(default_factory=list)          # plain sentences for the person (for example: 'made 80 columns wide because ...')


def default_ckpt() -> Path | None:
    """T2M_CKPT, else the exported bundle in app/model/, else app/model/ckpt.json -> {"path": ...}, else FROZEN.json's checkpoint, else None."""
    if os.environ.get("T2M_CKPT"):
        return Path(os.environ["T2M_CKPT"])
    if (ROOT / "app/model/t2m_ema.safetensors").exists():          # exported bundle (cloud / zip)
        return ROOT / "app/model"
    j = ROOT / "app/model/ckpt.json"
    if j.exists():
        return ROOT / json.loads(j.read_text())["path"]
    fz = ROOT / "FROZEN.json"
    if fz.exists():
        return ROOT / json.loads(fz.read_text())["checkpoint"]
    return None


MAX_PROMPT_CHARS = int(_C["validation"]["max_prompt_chars"])
VALID_WIDTHS = tuple(_C["widths"])


def validate_prompt(text) -> tuple[bool, str]:
    """Input validation for the UI and the service: (ok, message).  Never raises; the message is user-facing."""
    if not isinstance(text, str):
        return False, "The prompt must be text."
    t = text.strip()
    if not t:
        return False, "Please type a sentence describing the level (for example: 'full floor with two pipes')."
    if len(t) > MAX_PROMPT_CHARS:
        return False, f"That is {len(t)} characters; please keep the prompt under {MAX_PROMPT_CHARS}."
    if any(ord(c) < 32 and c not in "\n\t\r" for c in t):
        return False, "The prompt contains control characters; please type plain text."
    if re.search(r"\d\.\d|\d,\d{1,2}(?!\d)|\d-\d|\d\s+to\s+\d", re.sub(r"\b(?:world|level|stage|area)\s+\d+-\d+", "", t, flags=re.IGNORECASE)):
        return False, "Ranges and decimals (3-4 pipes, 2.5 pipes) are not supported: please give one whole number, for example '4 pipes'."
    if re.search(r"(?:^|[\s(,;:])-\d|^-\s*\d", t):
        return False, "Negative numbers do not make sense for a level (for example '-3 pipes'). Use 'no pipes' to rule something out."
    return True, ""


WARNING_TEXT = {      # normalizer warning code -> plain sentence for the person typing (the UI never shows raw codes)
    "BARE_PLURAL_DEFAULT": "You wrote a plural without a number, so a default amount was used.",
    "DUPLICATE_TOPIC": "The same kind of object was mentioned more than once: different words are added together, a repeated word keeps the last amount.",
    "EMPTY_SCENE": "Part of the sentence had no level words and was ignored.",
    "IMPLIED_COINS": "A coin line implies coins, so some coins were added to the request.",
    "NEGATION_FORBID": "Things you ruled out (no ...) are checked on the generated level.",
    "NEGATION_ONLY": "Only prohibitions were given, so a plain flat level is used as the starting point.",
    "POSITION_NOT_PLANNED": "Where things go (before / after / at the start or end) is NOT controlled: only how many of each. Use 'then' to put scenes in order.",
    "POSITION_PLANNED": "Before / after / between were turned into parts of the level in left-to-right order, and are checked on the generated tiles.",
    "POSITION_ADJACENT": "'Before / after the 2nd, 3rd ... pipe' was placed directly next to that pipe, in the gap between it and its neighbour.",
    "POSITION_REST": "You said how many go before (or after) that pipe, so the remaining ones were put on the other side of it.",
    "POSITION_MIDDLE": "Objects that are neither before the first nor after the last were placed somewhere among the reference objects (not at an exact spot).",
    "FLAT_REQUEST": "A flat level was asked for: a plain floor, and the level is checked to contain no enemies, pipes, coins, blocks or cannons.",
    "GAPS_NOT_VERIFIED": "Gaps in the floor or ceiling are requested from the model, but their number is NOT checked afterwards.",
    "POSITIONAL_IGNORED": "Words like left/right/top are not supported; the order of 'then' scenes is used instead.",
    "STYLE_HINT": "Difficulty words are noted but do not change the level yet.",
    "THEME_UNSUPPORTED": "Themes (castle, lava, snow...) are not supported and were ignored.",
    "TOO_MANY_SCENES": "Too many scenes; the last ones were merged.",
    "CANONICAL_PASSTHROUGH": "",
}


# Warnings that mean "part of the sentence did NOT shape the level".  The success banner must not say "counts match" without them.
NOT_FOLLOWED = ("POSITION_NOT_PLANNED", "POSITION_MIDDLE", "UNKNOWN_WORDS", "POSITIONAL_IGNORED", "THEME_UNSUPPORTED", "STYLE_HINT", "EMPTY_SCENE", "DUPLICATE_TOPIC", "CLAMPED")


def unfollowed_notes(norm: Normalized) -> list[str]:
    """Plain sentences for the parts of the sentence that were ignored or only approximated (empty = everything was followed)."""
    codes = list(norm.warnings) + [w for sc in norm.scenes for w in sc.warnings]
    exact = {t for sc in norm.scenes for t, (lo, hi) in sc.want.items() if lo == hi}          # amounts asked for as an exact number
    seen, out = set(), []
    for c in codes:
        if c.startswith("CLAMPED:") and c.split(":")[1] in exact:
            continue            # 'several -> a few' only changes the CAPTION sent to the model; an exact number is planned and verified on the level (browser audit: 5 pipes
                                # were delivered exactly while the banner said part of the sentence was not applied)
        if c.startswith(NOT_FOLLOWED) and c not in seen:
            seen.add(c)
            out.append(explain_warning(c))
    return [o for o in out if o]


def explain_warning(code: str) -> str:
    """Plain-English version of a normalizer warning code ('' = nothing worth telling the user)."""
    if code.startswith("CLAMPED:"):
        _, topic, change = code.split(":", 2)
        return f"The model only knows some amounts of {topic}: {change.replace('->', ' became ')}."
    if code.startswith("TYPO:"):
        a, b = code[5:].split(">", 1)
        return f"I read '{a}' as '{b}'. If that is not what you meant, please retype it."
    if code.startswith("UNKNOWN_WORDS:"):
        return f"These words were not understood and were ignored: {code.split(':', 1)[1].replace(',', ', ')}."
    if code.startswith("CONTRADICTION_ORDINAL:"):
        _, t, n_ref, n_have = code.split(":")
        return f"You refer to {t} number {n_ref} but ask for only {n_have}."
    if code == "UNKNOWN_WORDS":
        return ""                                            # the code WITH the words ("UNKNOWN_WORDS:img,src") carries the sentence; the bare code printed a stray 'unknown words'
    if code.startswith("CONTRADICTION_POSITION:"):
        return code.split(":", 1)[1]                         # already a full sentence ("2 coins are placed between the pipes but 3 in total: say where the other 1 go ...")
    if code.startswith("POSITION_REF:"):
        return ""                                            # internal marker for the verifier, nothing to tell the user
    if code.startswith("CONTRADICTION:"):
        return f"The sentence asks for and rules out the same thing ({code.split(':', 1)[1]})."
    return WARNING_TEXT.get(code, code.replace("_", " ").lower())


def validate_settings(seed, w, width) -> tuple[bool, str]:
    if not isinstance(seed, int) or isinstance(seed, bool) or not 0 <= seed <= 2**53 - 1:
        return False, "The seed must be an integer between 0 and 2^53-1."
    if not isinstance(w, (int, float)) or isinstance(w, bool) or not float(_C["cfg"]["min_w"]) <= float(w) <= float(_C["cfg"]["max_w"]):
        return False, "The prompt strength (CFG w) must be between {} and {}.".format(_C["cfg"]["min_w"], _C["cfg"]["max_w"]) + ""
    if width not in VALID_WIDTHS:
        return False, f"The width must be one of {VALID_WIDTHS}."
    return True, ""


class LevelService:
    def __init__(self, ckpt: str | Path | None = None, device: str | None = None):
        self.ckpt = Path(ckpt) if ckpt else default_ckpt()
        if self.ckpt is None or not self.ckpt.exists():
            raise FileNotFoundError("no model checkpoint: set T2M_CKPT or write app/model/ckpt.json")
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.profile = os.environ.get("T2M_PROFILE", "local")
        t0 = time.time()
        # a directory is an exported bundle (scripts/export_cloud_ckpt.py); a file is a training checkpoint
        self.bundle = load_exported(self.ckpt, self.device) if self.ckpt.is_dir() else load_ema_conditional(self.ckpt, self.device)
        self.load_seconds = time.time() - t0

    @property
    def fast_forced(self) -> bool:
        return self.device != "cuda"

    @staticmethod
    def preview(text: str) -> Normalized:
        return normalize(text)

    @staticmethod
    def fit_width(text: str, width: int) -> tuple[int, str | None]:
        """(width, note): the smallest offered width >= `width` where the sentence has room for what it asks, with a sentence saying so.
        Refusals that are not about room (contradiction, unsupported words ...) are raised unchanged."""
        from text2mario.generate import adherence
        norm = normalize(text)
        # A sentence with many ordered parts needs ~2 windows per part to come out exact (measured: 6 parts in 9 windows missed a pipe in 2 of 6 dense sentences,
        # same sentences are exact at 112): when auto-widening, move up to the narrowest offered width that gives each part two windows (if one exists).
        stride, win = adherence.STRIDE, adherence.WINDOW
        def need_windows(sc):                               # a part with several kinds or more than two objects needs a third window (measured: 99/100 -> the miss had 3 objects of 2 kinds in one part)
            objs = [lo for t, (lo, _) in sc.want.items() if t not in ("pipe", "upside down pipe") and lo > 0]
            return 3 if (len(objs) >= 2 or sum(objs) > 2) else 2
        need = sum(need_windows(sc) for sc in norm.scenes)
        if any(need_windows(sc) == 3 for sc in norm.scenes):
            need += 2                                       # spare windows for the mixed parts (their joint draws are the hardest ones)
        roomy = [x for x in sorted(VALID_WIDTHS) if x >= width and (x - win) // stride + 1 >= need]
        target = roomy[0] if roomy else max(VALID_WIDTHS)
        if len(norm.scenes) >= 4 and target > width and "POSITION_PLANNED" in norm.warnings:
            try:
                adherence.check_feasible(norm, target)
                return target, f"Your sentence has {len(norm.scenes)} ordered parts, so the level was made {target} columns wide to give each part room."
            except ValueError:
                pass
        try:
            adherence.check_feasible(norm, width)
            return width, None
        except ValueError as first:
            if not any(k in str(first) for k in ("fit", "room for")):
                raise
            for w2 in sorted(x for x in VALID_WIDTHS if x > width):
                try:
                    adherence.check_feasible(norm, w2)
                except ValueError:
                    continue
                return w2, f"Your sentence needs more room than {width} columns, so the level was made {w2} columns wide."
            raise first

    def run(self, text: str, *, seed: int, w: float = 5.0, width: int = 48, fast: bool = False, verify: bool = True,
            time_budget_s: float | None = None, auto_widen: bool = False, only_described: bool = False) -> RunResult:
        for ok, msg in (validate_prompt(text), validate_settings(seed, w, width)):
            if not ok:
                raise ValueError(msg)
        notes: list = []
        if auto_widen:
            width, note = self.fit_width(text, width)
            if note:
                notes.append(note)
        s = FAST if (fast or self.fast_forced) else FULL
        # the time guard applies on the cloud profile AND on any machine without a GPU: a CPU server cannot afford an unbounded search for a hard prompt
        # (Streamlit Community Cloud is CPU-only, and the profile variable may not have been set in its settings)
        guarded = self.profile == "cloud" or self.device != "cuda"
        budget = time_budget_s if time_budget_s is not None else (float(_C["cloud"]["time_budget_s"]) if guarded else None)
        t0 = time.time()
        lvl = generate(self.bundle, text, seed=seed, w=w, width=width, steps=s["steps"], resample_r=s["resample_r"],
                       device=self.device, verify=verify, profile=self.profile, time_budget_s=budget, checker_budget=s["checker_budget"],
                       only_described=only_described)
        # A dense sentence can still end 'unmet' for ONE seed (measured: the same sentence is met for most seeds).  The sampler is random, so a fresh start with another internal
        # seed is a legitimate retry: the level that is returned is always one that was checked, and the page says how many starts it took.
        restarts = 0
        for extra in range(int(_C.get("restarts", 2))):
            ad = (lvl.get("verification") or {}).get("adherence") or {}
            if not verify or ad.get("status") != "unmet" or (budget and time.time() - t0 > budget / 2):
                break
            restarts += 1
            again = generate(self.bundle, text, seed=seed + 7919 * restarts, w=w, width=width, steps=s["steps"], resample_r=s["resample_r"],
                             device=self.device, verify=verify, profile=self.profile, time_budget_s=budget, checker_budget=s["checker_budget"],
                             only_described=only_described)
            if ((again.get("verification") or {}).get("adherence") or {}).get("status") == "met":
                lvl = again                                    # the first start that is fully checked wins; otherwise the original level (and its honest 'unmet' list) stays
                break
        if restarts:
            lvl["verification"].setdefault("adherence", {})["restarts"] = restarts
        t_gen = time.time() - t0
        t1 = time.time()
        files = {"png": to_png_bytes(lvl), "json": json.dumps(lvl, indent=1).encode(),
                 "csv": grid_to_csv(level_grid(lvl)).encode(), "vglc": (grid_to_vglc_text(level_grid(lvl)) + "\n").encode(),
                 "html": build_game_html(lvl).encode()}
        return RunResult(lvl, {"generate_and_verify": round(t_gen, 2), "render": round(time.time() - t1, 2),
                               "total": round(time.time() - t0, 2)}, files, notes)
