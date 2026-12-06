"""Prompt adherence for full levels: plan counts across windows, then verify the RAW level against what was asked (audit P2).

Explain-me:
  What: the model was trained on 16x16 windows whose captions describe the whole window ("one pipe" = exactly one pipe in 16 columns).
        A prompt describes the whole level, so giving every window of a scene the scene caption asked for one pipe PER WINDOW
        (a 48-column level has 5 windows -> several pipes).  This module (1) turns each scene's requested counts into a
        level-level target, (2) writes each window's caption from what is still missing (plan_caption), and (3) counts the raw
        level with the repo's own detector and says which requested counts are met (evaluate); the generator resamples the offending
        window until they are met or the attempt budget ends.  No tile is ever edited here: a miss is reported, never hidden.
  In/Out: plan_caption(...) -> caption str;  evaluate(content, scenes, scene_of, ...) -> dict(status, constraints, unmet);
          check_feasible(norm, width) raises ValueError for requests that cannot be met (contradiction, too many for the width).
  Previous: text/normalizer.py (Scene.want / Scene.forbid).  Next: generate/full_level.py (the resample loop), app (message).
  Try: configs/generate/app.yaml -> adherence.enabled: false restores the old behaviour; max_new_per_window changes how objects are spread.
"""
from __future__ import annotations

import math
import re

import numpy as np

from text2mario.captions.grammar import CONCEPTS, counted_phrase, gap_word, parse_phrase, quantity_word
from text2mario.eval.count_audit import detector_objects
from text2mario.text import normalizer as N
from text2mario.utils import appcfg

_A = appcfg.load()["adherence"]
WINDOW, STRIDE = int(appcfg.load()["window"]), int(appcfg.load()["stride"])
COUNTED = [t for t in CONCEPTS if t not in ("floor", "ceiling")] + ["floor gap"]      # 'floor gap' = a hole in the bottom row, counted on the tiles (count_audit.floor_gaps)


def enabled() -> bool:
    return bool(_A["enabled"])


def count_as(topic: str) -> list[str]:
    """Detector topics that count as `topic` (a hanging or broken pipe is still 'a pipe' to the person looking at the level)."""
    return list(_A["count_as"].get(topic, [topic]))


def anchors(grid: np.ndarray) -> dict[str, list[int]]:
    """Requested topic -> sorted leftmost columns of the objects found in `grid` (detector definition, see eval/count_audit.py)."""
    det = detector_objects(grid) if grid.shape[1] >= 1 else {}
    if grid.shape[1] >= 1:
        det["loose block"] = brick_columns(grid)
    out = {t: sorted(a for d in count_as(t) for a in det.get(d, [])) for t in COUNTED}
    return out


def brick_columns(grid: np.ndarray) -> list[int]:
    """Column of every loose BRICK the player sees: a breakable-block tile that the detector reports as a loose block (one object per tile).
    The detector's own 'loose block' also counts ground bumps (tile X above the floor), which is right for the training captions but is terrain,
    not a block: "5 bricks" must never be answered with five bumps (strict-grader finding L1).  Metrics keep using the detector unchanged."""
    from text2mario.captions.detector import detect
    from text2mario.data import tiles as T
    g = np.asarray(grid)
    cols = []
    for d in detect(g):
        if d.topic == "loose block" and d.cells:
            cols += [c for r, c in d.cells if int(g[r, c]) == T.BREAKABLE]
    return sorted(cols)


def region_bounds(scene_of: list[int], width: int) -> list[tuple[int, int]]:
    """Columns each scene OWNS.  Window k owns the 8 columns it adds (cols 0-15 for window 0, 8k+8..8k+15 later); a scene owns the
    columns added by its windows.  An object belongs to a scene by its leftmost column."""
    firsts = {}
    for k, s in enumerate(scene_of):
        firsts.setdefault(s, k)
    order = sorted(firsts)
    starts = [0 if firsts[s] == 0 else firsts[s] * STRIDE + (WINDOW - STRIDE) for s in order]
    return [(starts[i], starts[i + 1] if i + 1 < len(order) else width) for i in range(len(order))]


def target_of(lo: int, hi: int) -> int:
    """Count to plan for a requested range: exact numbers as they are, a vague bucket at its middle (or its low end when open-ended)."""
    if hi - lo > 20 or _A["range_target"] == "low":
        return lo
    return lo + (hi - lo) // 2


def add_extras(norm) -> list[str]:
    """'Only what I describe': every kind of object that no part of the sentence asks for becomes a prohibition in EVERY scene, so the level contains exactly
    what was written (counts, places AND nothing else).  The prohibitions are implicit: the page does not list them unless one is violated.  A kind that
    is counted together with a requested kind (a hanging pipe counts as a pipe, a coin line implies coins) is not an extra.  Returns the extra kinds."""
    asked = {t for sc in norm.scenes for t in sc.want}
    covered = set(asked)
    for t in asked:
        covered |= set(count_as(t))
    if "coin line" in asked:
        covered.add("coin")
    if "coin" in asked:
        covered.add("coin line")
    extras = [t for t in COUNTED if t not in covered]
    for sc in norm.scenes:
        mine = [t for t in extras if t not in sc.forbid]
        if str(sc.topics.get("floor", "full")) != "full":                       # the sentence ASKED for pits / islands of floor: gaps are then requested, never an 'extra'
            mine = [t for t in mine if t != "floor gap"]
        if "ceiling" in sc.topics:                                              # a ceiling ('underground') is built from block shapes the detector also reports as clusters
            mine = [t for t in mine if t not in ("rectangular block cluster", "irregular block cluster", "loose block")]
        sc.extras = list(dict.fromkeys(list(sc.extras) + mine))
    return extras


def scene_forbids(norm) -> list[set]:
    """Topics each scene must NOT contain: what the sentence rules out ('no enemies') plus, with exclusive_scenes, what it asks for only in OTHER
    scenes ("one pipe, then two enemies": no enemy before the pipe, no pipe among the enemies) - that is what "then" means (ledger AD8)."""
    wanted = [set(sc.want) & set(COUNTED) for sc in norm.scenes]
    out = []
    for i, sc in enumerate(norm.scenes):
        f = {t for t in sc.forbid if t in COUNTED} | {t for t in getattr(sc, "extras", []) if t in COUNTED}
        if _A["exclusive_scenes"] and len(norm.scenes) > 1:
            f |= set().union(*(wanted[j] for j in range(len(wanted)) if j != i)) - wanted[i]
        # a person counts a staircase going the other way as a staircase too: "three staircases" must not become four because one goes down
        for asked, other in (("ascending staircase", "descending staircase"), ("descending staircase", "ascending staircase")):
            if asked in wanted[i] and other not in wanted[i]:
                f.add(other)
        out.append(f)
    return out


def need_columns(scene) -> float:
    """Columns a scene needs to hold what it must contain: the widest topic requirement from capacity_per_16_cols (8 = one window's new columns)."""
    cap, stretch, base = _A["capacity_per_16_cols"], _A.get("stretch_per_window", {}), _A["max_new_per_window"]
    need = [8.0]
    for t, (lo, _) in scene.want.items():
        if t in COUNTED:
            per = int(stretch.get(t, base.get(t, 1)))                       # most objects of this kind one window can be asked for ('three' has no caption word: 'a few' draws ~7)
            need.append(max(WINDOW * float(lo) / float(cap.get(t, 99)), STRIDE * math.ceil(lo / per)))    # GPU stress: 3 enemies in ONE window ended 'unmet' (the caption could only say 'a few')
    return max(need)


def scene_weights(norm) -> list[float] | None:
    """Columns each scene needs, only for sentences rewritten from before/after/between (text/positional.py).  None = the even split of windows
    that every other sentence uses (the behaviour measured so far)."""
    if "POSITION_PLANNED" not in norm.warnings:
        return None
    return [need_columns(sc) for sc in norm.scenes]


def allocate_windows(need: list[float], n: int) -> list[int]:
    """Windows per scene (sums to n, each >= 1): hand out the spare windows one by one to the scene whose needed columns are least covered.
    A scene owns 8 columns per window, the first scene 8 more (window 0 is 16 wide)."""
    counts = [1] * len(need)
    for _ in range(n - len(need)):
        i = max(range(len(need)), key=lambda j: need[j] / (STRIDE * counts[j] + (STRIDE if j == 0 else 0)))
        counts[i] += 1
    return counts


def constraints(norm) -> list[dict]:
    """Flat list of {scene, topic, lo, hi, implicit} from the normalized scenes (a prohibition is lo=hi=0; implicit = only implied by 'then')."""
    out = []
    forb = scene_forbids(norm)
    for i, sc in enumerate(norm.scenes):
        for t, (lo, hi) in sc.want.items():
            if t in COUNTED:
                out.append({"scene": i, "topic": t, "lo": int(lo), "hi": int(hi), "implicit": False})
        for t in sorted(forb[i]):
            out.append({"scene": i, "topic": t, "lo": 0, "hi": 0, "implicit": t not in sc.forbid})
    return out


_NUMBERED_PLACE = re.compile(r"\b(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten)\b[^.;]{0,40}\b(?:before|after|between|behind|in front of)\b")


def check_feasible(norm, width: int) -> None:
    """Raise ValueError (a user-facing sentence) when the request cannot be met at this width."""
    if any("upside down pipe" in sc.want for sc in norm.scenes):               # measured: 60-90 s of resampling on a GPU, then unmet; the cloud CPU never finishes it
        raise ValueError("Upside-down (hanging) pipes are not supported: the model almost never draws them where asked, so a level for this sentence "
                         "could not be checked in reasonable time. Ask for ordinary pipes, for example '2 pipes'.")
    for w in norm.warnings:
        if w.startswith("CONTRADICTION_ORDINAL:"):
            _, t, n_ref, n_have = w.split(":")
            raise ValueError(f"The sentence refers to pipe number {n_ref} but only asks for {n_have}: there is no {n_ref}th {t}. "
                             f"Ask for at least {n_ref} or refer to an earlier one.".replace("pipe number", f"{t} number"))
    for w in norm.warnings:
        if w.startswith("CONTRADICTION_POSITION:"):
            raise ValueError(w.split(":", 1)[1])
    bad = [w for w in norm.warnings if w.startswith("CONTRADICTION:")]
    if bad:
        topics = ", ".join(sorted({w.split(":", 1)[1] for w in bad}))
        raise ValueError(f"The sentence asks for and rules out the same thing ({topics}). Please say one or the other.")
    for w in norm.warnings:
        if w.startswith("UNSUPPORTED_PHRASE:"):
            raise ValueError(f"I can only build exact amounts and plain 'no X', so I cannot follow '{w.split(':', 1)[1]}'. "
                             "Please say it another way, for example '2 pipes' or 'no pipes'.")
    if "POSITION_NOT_PLANNED" in norm.warnings and _NUMBERED_PLACE.search(norm.text.lower()):
        raise ValueError("I could not work out exactly where each thing goes in that sentence, and guessing would give a level that is not what you wrote. "
                         "Please write each place as its own part, for example '3 coins between the first and second pipe, 2 enemies before the first pipe'.")
    if not norm.scenes:                                  # nothing mapped: an unconditioned random level would not be what was typed
        raise ValueError("I could not find anything I can build in that sentence (I know floors, gaps, pipes, enemies, coins, blocks, cannons, "
                         "platforms and staircases; themes such as castle or lava are not supported). Try: 'full floor with two pipes and a few "
                         "enemies', or 'flat level'.")
    if "TOO_MANY_SCENES" in norm.warnings:                               # the normalizer would have MERGED the last parts: order and counts would change silently
        raise ValueError("The sentence has more ordered parts than the widest level has windows (13). Please ask for fewer parts or fewer separate places.")
    windows = (width - WINDOW) // STRIDE + 1
    if len(norm.scenes) > windows:                                    # scene_for_windows would silently drop the last scenes
        raise ValueError(f"The sentence has {len(norm.scenes)} scenes but a {width}-column level has room for {windows}. "
                         "Choose a wider level or fewer scenes.")
    if "POSITION_PLANNED" in norm.warnings:                              # each part of a before/after/between sentence owns only its own columns
        own = [hi - lo for lo, hi in region_bounds(scene_for_windows_like(norm, windows), width)]
        n_win = [0] * len(norm.scenes)
        for si in scene_for_windows_like(norm, windows):
            n_win[si] += 1
        for i, sc in enumerate(norm.scenes):
            kinds = [t for t, (lo, _) in sc.want.items() if t in COUNTED and t not in ("pipe", "upside down pipe", "floor gap") and lo > 0]
            if len(kinds) >= 3 and interleave(sc, n_win[i]) is None:      # three kinds at once: 0 of 64 exact; two kinds still work jointly (8/8 coins+enemies at 80)
                raise ValueError(f"{' + '.join(kinds)} do not fit in their part of a {width}-column level: that part has {n_win[i]} windows and the model reliably places only one kind per window "
                                 "(all kinds at once almost never comes out exact). Ask for fewer or choose a wider level.")
            for t, (lo, _) in sc.want.items():
                per = int(_A.get("stretch_per_window", {}).get(t, _A["max_new_per_window"].get(t, 1)))     # the planner may ask for this many new objects in one window when a part is short of windows
                shared = sum(1 for tt, (l2, _) in sc.want.items() if tt in COUNTED and l2 > 0) >= 2     # two kinds in the same part compete for the same windows (measured: 3 enemies + 2 coins in 3 windows rarely came out exact)
                if shared and t in COUNTED and n_win[i] > 1 and lo + (1 if lo >= 3 else 0) > n_win[i] * per:        # one object per window at most and NO spare window: one unlucky window and the level cannot be exact
                    raise ValueError(f"{lo} x {t} do not fit in their part of a {width}-column level: that part has {n_win[i]} windows and one object fits per window, "
                                     f"with a spare window kept in case one misses. Ask for fewer or choose a wider level.")
                if t in COUNTED and n_win[i] == 1 and lo > max(per, 2):                 # one window holds at most 2 objects of a kind that a caption word can name ('three' does not exist)
                    raise ValueError(f"{lo} x {t} do not fit in their part of a {width}-column level: that part has only 1 window. Ask for fewer or choose a wider level.")
                cap = int(_A["capacity_per_16_cols"].get(t, 99) * own[i] / WINDOW)
                if t in COUNTED and lo > cap:
                    raise ValueError(f"{lo} x {t} do not fit in their part of a {width}-column level (about {cap} fit in {own[i]} columns). "
                                     "Ask for fewer or choose a wider level.")
    need: dict[str, int] = {}
    for c in constraints(norm):
        need[c["topic"]] = need.get(c["topic"], 0) + c["lo"]
    for t, n in need.items():
        cap = int(_A["capacity_per_16_cols"].get(t, 99) * width / WINDOW)
        if n > cap:
            raise ValueError(f"{n} x {t} will not fit in {width} columns (at most about {cap}). Ask for fewer or choose a wider level.")


def scene_for_windows_like(norm, n: int) -> list[int]:
    """The window -> scene map the generator will use for this sentence (same rule as generate.full_level.scene_for_windows)."""
    s, w = len(norm.scenes), scene_weights(norm)
    if not w or n < s:
        return [min(s - 1, k * s // n) for k in range(n)]
    return [i for i, c in enumerate(allocate_windows(w, n)) for _ in range(c)]


def _phrases_of(caption: str) -> list[str]:
    return [p.strip() for p in caption.split(".") if p.strip()]


def interleave(scene, m: int) -> dict | None:
    """One object KIND per window.  Measured on the frozen model (full floor + one cannon + one coin + one question block): 0 of 64 draws held all three exactly, while a single
    kind is hit 17-60% of the time; the model simply ignores some of several requested kinds.  When a part has enough windows, every window is therefore asked for ONE kind
    and the kinds follow each other: returns {kind: [objects the window must add, per window]} or None (fewer than two kinds, or not enough windows: the joint plan is used)."""
    kinds = [t for t, (lo, _) in scene.want.items() if t in COUNTED and t not in ("pipe", "upside down pipe", "floor gap") and lo > 0]
    if len(kinds) < 2:
        return None
    stretch = _A.get("stretch_per_window", {})
    for chunk_mode in ("one", "stretch"):
        tasks = []
        for t in kinds:
            lo = int(scene.want[t][0])
            per = 1 if chunk_mode == "one" else int(stretch.get(t, 1))
            tasks += [(t, min(per, lo - done)) for done in range(0, lo, per)]
        if len(tasks) <= m:
            break
    else:
        return None
    sched = {t: [0] * m for t in kinds}
    for j, (t, c) in enumerate(tasks):
        sched[t][min(m - 1, int((j + 0.5) * m / len(tasks)))] += c        # spread the tasks evenly over the part's windows
    return sched


def plan_caption(scene, scene_caption: str, k: int, first_k: int, last_k: int, content_before: np.ndarray | None, region_start: int):
    """-> (caption, plan) for window k of a scene spanning windows first_k..last_k.

    plan = {topic: how many objects of that topic window k must ADD in its 8 new columns}.  For each requested topic:
    cumulative = round((i+1) * target / m) for the i-th of the scene's m windows, `done` = objects of this scene already in the finished
    columns, the window adds cumulative - done (0..max_new_per_window), so a shortfall is made up later and a surplus is not repeated.
    The caption names ONLY what must be new.  Measured on the frozen model: with a pipe already inside the known half, the caption
    'one pipe' gave ANOTHER pipe in the new half in 19/24 samples, while a caption without pipes gave none (24/24), so describing the
    known half truthfully would double the count (reports/audit/NOTES_planner.md)."""
    if not _A["plan"] or not scene.want:
        return scene_caption, {}
    m, i = last_k - first_k + 1, k - first_k
    have = anchors(content_before) if content_before is not None and content_before.shape[1] else {t: [] for t in COUNTED}
    base = [p for p in _phrases_of(scene_caption) if parse_phrase(p)[0] in ("floor", "ceiling")]
    if _A["default_floor"] and not any(parse_phrase(p)[0] == "floor" for p in base):
        base.insert(0, str(_A["default_floor"]))         # measured: a complete caption ("full floor. one pipe.") is hit more often than "one pipe."
    if "floor gap" in (set(scene.forbid) | set(getattr(scene, "extras", [])) | set(scene.want)):      # gaps are counted per window: the window asks for a whole floor unless it is given a gap below
        base = ["full floor" if parse_phrase(p)[0] == "floor" else p for p in base]          # no gaps wanted here: the window is asked for a whole floor
    phrases, plan = list(base), {}
    sched = interleave(scene, m) if _A.get("interleave", True) else None
    for t in COUNTED:
        if t in scene.forbid or t not in scene.want:
            continue
        lo, hi = scene.want[t]
        tgt = target_of(lo, hi)
        done = sum(1 for a in have[t] if a >= region_start)
        cum = math.floor((i + 1) * tgt / m + 0.5) if k < last_k else tgt          # +0.5: a single object lands mid-scene, not at its end
        cap = max(int(_A["max_new_per_window"].get(t, 1)), math.ceil(tgt / m))      # never below what the scene needs per window
        new = max(0, min(cap, cum - done))
        if sched and t in sched:                                                  # one kind per window: this window's task, plus whatever an earlier window missed
            cum = sum(sched[t][:i + 1]) if k < last_k else tgt
            new = max(0, min(max(cap, int(_A.get("stretch_per_window", {}).get(t, 1))), cum - done))
        plan[t] = new
        if t == "floor gap":                             # a gap is a property of the floor phrase: "floor with one gap" replaces "full floor" in the windows that must add one
            if new > 0:
                phrases = [p for p in phrases if parse_phrase(p)[0] != "floor"] + [f"floor with {quantity_word(new)} {gap_word(new)}"]
            continue
        if new > 0:
            b = N._clamp(t, N.bucket(new), [])
            phrases.append(counted_phrase(t, N.BUCKET_REP[b]))
    return "".join(p + ". " for p in phrases).strip() or str(_A["neutral_caption"]), plan


def has_constraints(scene, forbid=None) -> bool:
    """Does this scene ask for (or rule out) any counted topic?  Scenes with only floor/ceiling phrases need no count check."""
    forbid = set(scene.forbid) if forbid is None else forbid
    return bool(forbid & set(COUNTED)) or bool(scene.want)


def window_miss(win: np.ndarray, k: int, scene, plan: dict, forbid=None) -> int:
    """How far window k is from its plan in its NEW columns: sum over requested topics of |added - planned|, plus every object of a
    forbidden topic.  0 = exactly what was asked.  Cheap local check used to redraw just this window (evaluate() stays the final judge)."""
    c0 = 0 if k == 0 else STRIDE
    a = anchors(win)
    forbid = set(scene.forbid) if forbid is None else forbid
    miss = 0
    for t in COUNTED:
        n_new = sum(1 for x in a[t] if x >= c0)
        if t in forbid:
            miss += n_new
        elif t in scene.want:
            miss += abs(n_new - plan.get(t, 0))
    if _A.get("prefer_clean_windows", False):               # a broken pipe / cannon fragment in the NEW columns is a defect too: among the candidates the cleanest wins
        det = detector_objects(win)
        miss += sum(1 for x in det.get("broken pipe", []) if x >= c0) + sum(1 for x in det.get("broken cannon", []) if x >= c0)
    return miss


def window_ok(win: np.ndarray, k: int, scene, plan: dict, forbid=None) -> bool:
    return window_miss(win, k, scene, plan, forbid) == 0


def evaluate(content: np.ndarray, norm, scene_of: list[int], width: int) -> dict:
    """Count the RAW content and compare with every constraint.  status: met | unmet | not_applicable."""
    cons = constraints(norm)
    if not cons:
        return {"status": "not_applicable", "constraints": [], "unmet": []}
    a = anchors(content)
    bounds = region_bounds(scene_of, width)
    ref = next((w.split(":", 1)[1] for w in norm.warnings if w.startswith("POSITION_REF:")), None)
    ref_spans = [(x, x + int(_A.get("ref_width", {}).get(ref, 1))) for x in a.get(ref, [])] if ref else []
    rows = []
    for c in cons:
        lo_c, hi_c = bounds[min(c["scene"], len(bounds) - 1)]
        pos = [x for x in a[c["topic"]] if lo_c <= x < hi_c]
        if ref and c["topic"] != ref and c["hi"] > 0:                  # 'before / after the pipe': an object standing OVER a pipe is neither before nor after it,
            pos = [x for x in pos if not any(s <= x < e for s, e in ref_spans)]    # so it does not count (a prohibition still sees it: hi == 0 rows keep every object)
        rows.append({**c, "got": len(pos), "met": c["lo"] <= len(pos) <= c["hi"], "anchors": pos, "region": [lo_c, hi_c]})
    unmet = [r for r in rows if not r["met"]]
    return {"status": "met" if not unmet else "unmet", "constraints": rows, "unmet": unmet}


def evaluate_both(content: np.ndarray, norm, scene_of: list[int], width: int) -> dict:
    """evaluate() on the RAW content AND on what the player will see (the display repair deletes a pipe/cannon cut in half by the end-of-level
    template).  The worse of the two decides, so a count is never met only on paper (audit2 H8: 1 level in 15 showed 2 pipes for 3 raw).
    Nothing is edited: the display copy is only counted, and the raw count stays the reported one when both agree."""
    from text2mario.generate.framing import LEAD, frame
    from text2mario.generate.sanitizer import repair
    raw = evaluate(content, norm, scene_of, width)
    if raw["status"] == "not_applicable":
        return raw
    shown = repair(frame(content)[0])[0][:, LEAD:LEAD + content.shape[1]]
    disp = evaluate(shown, norm, scene_of, width)
    return disp if len(disp["unmet"]) > len(raw["unmet"]) else raw


def window_to_resample(row: dict, scene_of: list[int], n_windows: int, win_plans: list | None = None) -> int:
    """Which window to resample for one unmet constraint: the window that owns the first surplus object, or for a shortfall the first window
    whose PLAN asked for more of the topic than its owned columns hold (else the first window of the scene that holds none)."""
    owner = lambda col: 0 if col < WINDOW else min(n_windows - 1, (col - (WINDOW - STRIDE)) // STRIDE)
    if row["got"] > row["hi"]:
        return owner(row["anchors"][row["hi"]])
    ks = [k for k, s in enumerate(scene_of) if s == row["scene"]]
    if win_plans:
        for k in ks:                                                  # a tower drawn at the end of window k is often extended by window k+1 into a block
            c0 = 0 if k == 0 else k * STRIDE + (WINDOW - STRIDE)
            c1 = WINDOW if k == 0 else c0 + STRIDE
            if (win_plans[k] or {}).get(row["topic"], 0) > sum(1 for x in row["anchors"] if c0 <= x < c1):
                return k
    for k in ks:
        c0 = 0 if k == 0 else k * STRIDE + (WINDOW - STRIDE)
        c1 = WINDOW if k == 0 else c0 + STRIDE
        if not any(c0 <= x < c1 for x in row["anchors"]):
            return k
    return ks[-1]
