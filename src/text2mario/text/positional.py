"""Exact positions from words: 'before the first pipe', 'after the last pipe', 'between the pipes' become ordered scenes.

Explain-me:
  What: the model only understands counts inside 16-column windows, so "3 enemies before the first pipe and 2 after the last pipe" cannot be
        sent to it.  But the app already knows how to build ordered scenes ("A, then B, then C") and to check each scene's region on the RAW
        level, with objects wanted in only one scene ruled out of the others (ledger AD8).  This module REWRITES the positional sentence into
        that form:  "3 pipes and 5 enemies, 3 enemies before the first pipe and 2 after the last pipe"  ->
        "3 enemies then 3 pipes then 2 enemies": pipes exist only in the middle scene, so every enemy of the first scene is before the first
        pipe and every enemy of the last scene is after the last pipe - and the existing verifier proves it on the generated tiles.
  In/Out: rewrite(text) -> None (nothing positional) | Rewrite(text=new sentence, warnings=[...]) | Rewrite(text=original, warnings=["CONTRADICTION_POSITION:..."]).
  Previous: text/normalizer.py (_split_scenes calls it).  Next: the normal scene pipeline, then generate/adherence.py (region check).
  Try: configs/generate/app.yaml -> adherence.capacity_per_16_cols decides how many windows each part gets.
  Limits (said to the user, never hidden): one reference object kind per sentence; 'between' needs exactly two reference objects; 'the rest'
  of a total that is neither before nor after goes somewhere among the reference objects (warning POSITION_MIDDLE).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from text2mario.text import normalizer as N

_WORD = r"(?!(?:and|then|with|or|but|plus|so|before|after|between|the|to)\b)[a-z]+"
_NOUN = rf"{_WORD}(?: {_WORD})?"
_NUM = r"(?:\d+|" + "|".join(sorted((w for w in N.NUMBERS if N.NUMBERS[w] <= 20), key=len, reverse=True)) + r"|an?)"
_LEAD = r"(?:(?:and|,)\s+)?(?:the\s+(?:first|last|other|remaining|rest)\s+)?"
BEFORE_AFTER = re.compile(rf"{_LEAD}(?P<q>{_NUM})\s+(?:(?P<ent>{_NOUN})\s+)?(?P<rel>before|after)\s+the\s+(?P<which>first|last)(?:\s+(?P<ref>{_NOUN}))?")
BETWEEN = re.compile(rf"{_LEAD}(?P<q>{_NUM})\s+(?:(?P<ent>{_NOUN})\s+)?between\s+(?:the\s+)?(?:(?P<fs>first and (?:the )?second)\s+|(?:two|2)\s+)?(?P<ref>{_NOUN})")


@dataclass
class Rewrite:
    text: str
    warnings: list = field(default_factory=list)


def _num(tok: str) -> int:
    tok = tok.strip()
    return 1 if tok in ("a", "an") else int(tok) if tok.isdigit() else N.NUMBERS[tok]


def _topic(phrase: str | None) -> str | None:
    """Canonical topic of a noun phrase typed by the user ('tubes' -> 'pipe'), or None."""
    if not phrase:
        return None
    spans, _ = N._match_nouns(N._tokens(phrase))
    return spans[0][2] if spans else None


def _noun_before(prefix: str, not_topic: str | None) -> str | None:
    """'5 enemies, 3 before the first pipe': the object the bare '3' belongs to = the last counted noun typed earlier (as the user wrote it)."""
    toks = N._tokens(prefix)
    spans, _ = N._match_nouns(toks)
    for a, b, topic, *_ in reversed(spans):
        if topic != not_topic and topic not in ("floor", "ceiling"):
            return " ".join(toks[a:b])
    return None


def _fail(text: str, msg: str) -> Rewrite:
    return Rewrite(text, [f"CONTRADICTION_POSITION:{msg}"])


def _phrase(n: int, surface: str) -> str:
    return f"{n} {surface}"


def _exact(want: dict, topic: str) -> int | None:
    """The exact number the rest of the sentence asks for, or None (absent or vague like 'several')."""
    lo_hi = want.get(topic)
    return int(lo_hi[0]) if lo_hi and lo_hi[0] == lo_hi[1] else None


def rewrite(text: str) -> Rewrite | None:
    """See the module docstring.  `text` is already lower-cased and whitespace-normalised."""
    if not re.search(r"\b(before|after|between)\b", text):
        return None
    btw = BETWEEN.search(text)
    clauses = list(BEFORE_AFTER.finditer(text))
    if btw and clauses:
        return _fail(text, "Use either 'before the first / after the last' or 'between', not both in one sentence.")
    if btw:
        return _between(text, btw)
    if not clauses:
        return None
    return _before_after(text, clauses)


_LEFTOVER = re.compile(r"\b(?:before|after|between|beyond|past|rest|remaining|others?|first|second|third|last|\d+(?:st|nd|rd|th)|start|end|beginning)\b")


def _rest_scene(text: str, spans: list[tuple[int, int]]):
    """Parse what is left of the sentence once the positional clauses are cut out (totals, other objects, prohibitions)."""
    keep, pos = [], 0
    for a, b in sorted(spans):
        keep.append(text[pos:a])
        pos = b
    keep.append(text[pos:])
    rest = " ".join(keep)
    return N._scene(re.sub(r"\s+", " ", rest)), rest


def _before_after(text: str, clauses: list) -> Rewrite | None:
    ents: dict[str, dict] = {}                       # entity topic -> {"surface", "before", "after"}
    ref_topic = ref_surface = None
    last_ent = None
    for m in clauses:
        if (m["rel"], m["which"]) not in (("before", "first"), ("after", "last")):
            return None                              # 'before the last pipe' etc.: not supported, the old 'NOT controlled' notice applies
        ent_s = m["ent"] or last_ent or _noun_before(text[:m.start()], _topic(m["ref"]))
        if ent_s is None:
            return _fail(text, "I could not tell what to put before / after the pipe: say for example '3 enemies before the first pipe'.")
        last_ent = ent_s
        et = _topic(ent_s)
        rt = _topic(m["ref"]) if m["ref"] else ref_topic or next((_topic(x["ref"]) for x in clauses if x["ref"]), None)
        if et is None or rt is None:
            return None if m["ref"] else _fail(text, "After 'the last' / 'the first' say what it is (for example 'after the last pipe').")
        if ref_topic not in (None, rt):
            return _fail(text, "Only one kind of reference object (for example the pipe) is supported in one sentence.")
        if et == rt:
            return _fail(text, f"'{ent_s}' cannot be placed before or after itself.")
        ref_topic, ref_surface = rt, m["ref"] or ref_surface or _surface(text, rt) or rt
        e = ents.setdefault(et, {"surface": ent_s, "before": 0, "after": 0})
        e[m["rel"]] += _num(m["q"])
    rest, rest_text = _rest_scene(text, [m.span() for m in clauses])
    if _LEFTOVER.search(rest_text):                  # a position phrase we did not understand is left over: never rewrite around it (it would vanish)
        return None
    want = rest.want if rest else {}
    n_ref = _exact(want, ref_topic)
    if n_ref is None:
        return _fail(text, f"Say exactly how many {ref_topic}s you want, in the same sentence (for example '3 {ref_topic}s'), so I can place things before the first and after the last.")
    first_items, last_items, mid_items, warns = [], [], [], ["POSITION_PLANNED"]
    for et, e in ents.items():
        total = _exact(want, et)
        used = e["before"] + e["after"]
        if total is None and et in want:
            return _fail(text, f"Use an exact number for the {e['surface']} (not a vague word) when you say where they go.")
        mid = (total if total is not None else used) - used
        if mid < 0:
            return _fail(text, f"That is {e['before']} before + {e['after']} after = {used} {e['surface']}, but the total is only {total}.")
        if e["before"]:
            first_items.append(_phrase(e["before"], e["surface"]))
        if e["after"]:
            last_items.append(_phrase(e["after"], e["surface"]))
        if mid:
            mid_items.append(_phrase(mid, e["surface"]))
            warns.append("POSITION_MIDDLE")
    other = [_phrase(int(lo), t) for t, (lo, hi) in want.items() if t not in ents and t != ref_topic and lo == hi]
    middle = " and ".join([_phrase(n_ref, ref_surface)] + mid_items + other)
    scenes = [" and ".join(first_items), middle, " and ".join(last_items)]
    forbid = "".join(f" and no {t}" for t in (rest.forbid if rest else []))
    return Rewrite(" then ".join(s + forbid for s in scenes if s), warns)


def _surface(text: str, topic: str) -> str | None:
    """The noun phrase the user typed for `topic` (so the rewritten sentence uses their own words, plural or not)."""
    toks = N._tokens(text)
    spans, _ = N._match_nouns(toks)
    return next((" ".join(toks[a:b]) for a, b, t, *_ in spans if t == topic), None)


def _between(text: str, m) -> Rewrite | None:
    rt = _topic(m["ref"])
    ent_s = m["ent"] or _noun_before(text[:m.start()], rt)
    et = _topic(ent_s)
    rest, _ = _rest_scene(text, [m.span()])
    want = rest.want if rest else {}
    if rt is None and m["ref"] in ("them", "those"):          # 'between them': the one other object kind asked for twice
        twos = [t for t, (lo, hi) in want.items() if t != et and lo == hi == 2]
        rt = twos[0] if len(twos) == 1 else None
    if et is None or rt is None or et == rt:
        return None
    n_ref, n_ent = _exact(want, rt), _num(m["q"])
    ref_surface = _surface(text, rt) or rt
    if m["fs"] and n_ref and n_ref >= 2:                         # "between the first and second pipe": enemies sit between pipe 1 and pipe 2 only
        other = [_phrase(int(lo), t) for t, (lo, hi) in want.items() if t not in (et, rt) and lo == hi]
        forbid = "".join(f" and no {t}" for t in (rest.forbid if rest else []))
        total = _exact(want, et)
        if total is not None and total != n_ent:
            return _fail(text, f"{n_ent} {ent_s} between the first and second {ref_surface} but {total} in total: say where the other {abs(total - n_ent)} go, or use the same number.")
        rest_pipes = _phrase(n_ref - 1, ref_surface) + (" and " + " and ".join(other) if other else "")
        return Rewrite(" then ".join(x + forbid for x in (f"1 {ref_surface}", _phrase(n_ent, ent_s), rest_pipes)), ["POSITION_PLANNED"])
    if n_ref != 2:
        return _fail(text, f"'Between' needs exactly two {ref_surface}: say '2 {ref_surface}' (for 3 or more, say between which two, for example 'then').")
    total = _exact(want, et)
    if total is not None and total != n_ent:
        return _fail(text, f"{n_ent} {ent_s} between the {ref_surface} but {total} in total: say where the other {abs(total - n_ent)} go, or use the same number.")
    other = [_phrase(int(lo), t) for t, (lo, hi) in want.items() if t not in (et, rt) and lo == hi]
    forbid = "".join(f" and no {t}" for t in (rest.forbid if rest else []))
    scenes = [f"1 {ref_surface}" + (" and " + " and ".join(other) if other else ""), _phrase(n_ent, ent_s), f"1 {ref_surface}"]
    return Rewrite(" then ".join(s + forbid for s in scenes), ["POSITION_PLANNED"])
