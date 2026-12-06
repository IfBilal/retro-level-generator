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
  Slot model: with n reference objects (pipes) there are n+1 SLOTS: before pipe 1, between pipe i and i+1, after the last pipe.  Every clause fills
  a slot with a count; the slots become the ordered scenes (consecutive pipes are merged into one scene).  Clause forms understood:
    numbers      "3 enemies before the first pipe", "2 after the last pipe", "4 enemies between the first and second pipe", "3 between them"
    all / rest   "all the enemies after the last pipe", "the rest after the last pipe", "the other 2 enemies after the last pipe"
    ordinals     "the first enemy before the first pipe and the second enemy after the last pipe": enemies are numbered LEFT TO RIGHT, so
                 "enemy 2 after the last pipe" puts enemies 2..total after it (total - 2 + 1 of them); "the first enemy before the first pipe" puts
                 one enemy before it; "the first enemy between the first and second pipe" puts one there (and none before pipe 1).
  Limits (said to the user, never hidden): one reference object kind per sentence; 'between them' needs exactly two reference objects; what is not placed by
  any clause goes somewhere among the reference objects (warning POSITION_MIDDLE).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from text2mario.text import normalizer as N

_ORDW = "first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth"
_ORD = {w: i + 1 for i, w in enumerate(_ORDW.split("|"))}
LAST = 10 ** 6                                        # "the last enemy": numbered by the total, resolved once the total is known
_VERBS = r"(?:be|go|goes|come|comes|stand|stands|sit|sits|is|are|appear|appears|placed|put|located)"
_COP = rf"(?:(?:(?:should|must|will|can|to)\s+)?{_VERBS}\s+)?"
_STOPW = rf"and|then|with|or|but|plus|so|before|after|between|the|to|should|must|will|can|{_VERBS}"
_WORD = rf"(?!(?:{_STOPW})\b)[a-z]+"
_NOUN = rf"{_WORD}(?: {_WORD})?"
_NUM = r"(?:\d+|" + "|".join(sorted((w for w in N.NUMBERS if N.NUMBERS[w] <= 20), key=len, reverse=True)) + r"|an?)"
_LEAD = r"(?:(?:and|,)\s+)?(?:the\s+(?:first|last|other|remaining|rest)\s+)?"
_LEAD0 = r"(?:(?:and|,)\s+)?"
_REL = rf"(?:(?:right|just|directly|immediately|straight)\s+)?(?P<rel>before|after)\s+the\s+(?P<which>{_ORDW}|last)(?:\s+(?P<ref>{_NOUN}))?"
_NOTNUM = rf"(?!(?:{_NUM}|first|second|third|fourth|fifth|sixth|last|other|others|remaining|rest)\b)"
# priority order: the first pattern that claims a stretch of text wins
ORDINAL = re.compile(rf"{_LEAD0}(?:the\s+)?(?P<ord>{_ORDW}|last)\s+(?!(?:\d|{_NUM})\b)(?P<ent>{_NOUN})\s+{_COP}(?:{_REL}|between\s+the\s+(?P<o1>{_ORDW})\s+and\s+(?:the\s+)?(?P<o2>{_ORDW})\s+(?P<ref2>{_NOUN}))")
EACH = re.compile(rf"{_LEAD}(?P<q>{_NUM})\s+(?:(?P<ent>{_NOUN})\s+)?{_COP}(?:(?P<rel>before|after)\s+(?:each|every)\s+(?:of\s+(?:the\s+)?(?:(?P<sub>first|last)\s+(?P<k>{_NUM})\s+)?)?(?P<ref>{_NOUN})|between\s+(?:each|every)\s+(?:two\s+|pair\s+of\s+)?(?P<ref2>{_NOUN}))")
ALL_OF = re.compile(rf"{_LEAD0}(?:all(?:\s+of)?(?:\s+the)?|every|both(?:\s+the)?)\s+(?:(?P<ent>{_NOUN})\s+)?{_COP}{_REL}")
ALL_THE = re.compile(rf"{_LEAD0}the\s+{_NOTNUM}(?P<ent>{_NOUN})\s+{_COP}{_REL}")           # "the enemies should come after the last pipe" = all of them
REST_OF = re.compile(rf"{_LEAD0}(?:the\s+)?(?:rest|remaining(?:\s+ones)?|others?)(?:\s+of\s+the\s+(?P<ent>{_NOUN}))?\s+{_COP}{_REL}")
BEFORE_AFTER = re.compile(rf"{_LEAD}(?:the\s+)?(?P<q>{_NUM})\s+(?:(?P<ent>{_NOUN})\s+)?{_COP}{_REL}")
BETWEEN = re.compile(rf"{_LEAD}(?P<q>{_NUM}|all(?:\s+of)?(?:\s+the)?|both(?:\s+the)?)\s+(?:(?P<ent>{_NOUN})\s+)?{_COP}between\s+(?:the\s+)?(?:(?P<fs>(?P<o1>{_ORDW}) and (?:the )?(?P<o2>{_ORDW}|last))\s+|(?P<ft>(?:first|last)\s+(?:two|2))\s+|(?:two|2)\s+)?(?P<ref>{_NOUN})")
_PATTERNS = (("ord", ORDINAL), ("each", EACH), ("all", ALL_OF), ("allthe", ALL_THE), ("rest", REST_OF), ("num", BEFORE_AFTER), ("btw", BETWEEN))
# words for before / after that people use; only when a reference follows ("in front of THE first pipe"), so ordinary sentences are untouched
_BEFORE_SYN = re.compile(r"\b(?:in front of|ahead of|to the left of|on the left of|left of|prior to)\s+(?=(?:the|all|each|every)\b)")
_AFTER_SYN = re.compile(r"\b(?:behind|beyond|past|to the right of|on the right of|right of|further than)\s+(?=(?:the|all|each|every)\b)")
_ALL_REF = re.compile(r"\b(before|after)\s+all(?:\s+of)?\s+the\s+")


_ORD_NAMES = _ORDW.split("|")
_DIGIT_ORD = re.compile(r"\b(10|[1-9])(?:st|nd|rd|th)\b")
_NOUN_NUM2 = re.compile(rf"\b(?P<n>{_NOUN})s?\s+(?:(?:number|no\.?|#)\s*)?(?P<a>10|[1-9])\s+(?:and|to)\s+(?:(?P=n)s?\s+)?(?:(?:number|no\.?|#)\s*)?(?P<b>10|[1-9])\b(?!\s+(?!and\b|then\b)[a-z])")
_NOUN_NUM1 = re.compile(rf"\b(?P<n>{_NOUN})\s+(?:(?:number|no\.?|#)\s*)?(?P<a>10|[1-9])\b(?!\s+(?!and\b|then\b)[a-z])")


def _ordinals_to_words(text: str) -> str:
    """'between the 1st and 2nd pipe' / 'between pipe 1 and pipe 2' / 'before pipe 3' -> the spelled-out ordinals the grammar reads ('the first and second pipe', 'the third pipe')."""
    text = _DIGIT_ORD.sub(lambda m: _ORD_NAMES[int(m.group(1)) - 1], text)
    text = _NOUN_NUM2.sub(lambda m: f"the {_ORD_NAMES[int(m.group('a')) - 1]} and {_ORD_NAMES[int(m.group('b')) - 1]} {m.group('n')}", text)
    return _NOUN_NUM1.sub(lambda m: f"the {_ORD_NAMES[int(m.group('a')) - 1]} {m.group('n')}", text)


_IN_THE_GAP = re.compile(r"\b(?:in|inside|within|on)\s+the\s+(?:gap|gaps|space|spaces|area|stretch|section|part|zone|region|distance|ground|floor)\s+(?=between\b)")
_REPEAT_REF = re.compile(rf"\bthe\s+(?P<a>{_ORDW})\s+(?P<n>{_NOUN})\s+and\s+(?:the\s+)?(?P<b>{_ORDW}|last)\s+(?P=n)s?\b")


def _tidy_between(text: str) -> str:
    """'in the gap between pipe 1 and pipe 2' -> 'between ...' (the word 'gap' there is not a floor gap);  'the first pipe and the second pipe' -> 'the first and second pipe'."""
    text = _IN_THE_GAP.sub("", text)
    return _REPEAT_REF.sub(lambda m: f"the {m.group('a')} and {m.group('b')} {m.group('n')}", text)


def _canon_words(text: str) -> str:
    """'in front of the first pipe' -> 'before the first pipe'; 'after all the pipes' -> 'after the last pipes'; 'before all the pipes' -> 'before the first pipes'."""
    text = re.sub(r"\bboth(?:\s+the)?\s+(?=[a-z])", "2 ", text)                    # 'both coins before the first pipe' = '2 coins ...'
    text = _ordinals_to_words(text)
    text = _tidy_between(text)
    text = _BEFORE_SYN.sub("before ", text)
    text = _AFTER_SYN.sub("after ", text)
    return _ALL_REF.sub(lambda m: f"{m.group(1)} the {'first' if m.group(1) == 'before' else 'last'} ", text)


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
    if not spans:
        return None
    return "floor gap" if spans[0][4] == "gap" else spans[0][2]            # 'gaps / pits / holes' are floor gaps: countable and placeable like any object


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
    text = _canon_words(text)
    if not re.search(r"\b(before|after|between)\b", text):
        return None
    text = _plain_reference(text)
    clauses = _clauses(text)
    if not clauses:
        return None
    return _build(text, clauses)


_NO_CLAUSE = re.compile(rf"(?:(?:,|;|and)\s+)?(?:with\s+)?(?:no|zero|0)\s+(?P<ent>{_NOUN})\s+{_COP}(?:between\s+the\s+(?:{_ORDW})\s+and\s+(?:the\s+)?(?:{_ORDW}|last)|(?:before|after)\s+the\s+(?:{_ORDW}|last))\s+(?P<ref>{_NOUN})")


def _plain_reference(text: str) -> str:
    """Everyday ways to name the reference that carry no ordinal: "before the pipe" = before the first pipe, "after the pipes" = after the last pipe,
    "one pipe with 3 coins before it" (a single pipe) and a "no X between the first and second pipe" clause that only repeats what the positive clauses of the
    same object already fix (the rewritten sentence puts nothing anywhere else)."""
    text = re.sub(r"\bbefore\s+the\s+(pipes?)\b", lambda m: "before the first pipe", text)
    text = re.sub(r"\bafter\s+the\s+(pipes?)\b", lambda m: "after the last pipe", text)
    if len(re.findall(r"\bpipes?\b", text)) == 1:                      # exactly one pipe is named: 'it' can only mean that pipe
        text = re.sub(r"\bbefore\s+it\b", "before the first pipe", text)
        text = re.sub(r"\bafter\s+it\b", "after the last pipe", text)
    for m in list(_NO_CLAUSE.finditer(text)):
        ent = _topic(m.group("ent"))
        others = [x for x in re.finditer(rf"(?:\d+|{_NUM})\s+{re.escape(m.group('ent').strip())}", text) if not (m.start() <= x.start() < m.end())]
        if ent and others and not re.search(r"\b(?:\d+|" + "|".join(N.NUMBERS) + rf")\s+{re.escape(m.group('ent').strip())}s?\b(?!\s+(?:before|after|between))", text.replace(m.group(0), "")):
            text = text.replace(m.group(0), "", 1)
    return re.sub(r"\s+", " ", text).strip()


_LEFTOVER = re.compile(r"\b(?:before|after|between|beyond|past|rest|remaining|others?|first|second|third|last|\d+(?:st|nd|rd|th)|start|end|beginning)\b")


def _clauses(text: str) -> list[dict]:
    """Every positional clause in the sentence as a dict {kind, m, span}; overlapping matches are resolved by pattern priority."""
    taken: list[tuple[int, int]] = []
    out = []
    for kind, rx in _PATTERNS:
        for m in rx.finditer(text):
            a, b = m.span()
            if any(a < y and x < b for x, y in taken):
                continue
            taken.append((a, b))
            out.append({"kind": kind, "m": m, "span": (a, b)})
    return sorted(out, key=lambda c: c["span"][0])


def _rest_scene(text: str, spans: list[tuple[int, int]]):
    """Parse what is left of the sentence once the positional clauses are cut out (totals, other objects, prohibitions)."""
    keep, pos = [], 0
    for a, b in sorted(spans):
        keep.append(text[pos:a])
        pos = b
    keep.append(text[pos:])
    rest = " ".join(keep)
    return N._scene(re.sub(r"\s+", " ", rest)), rest


def _build(text: str, clauses: list[dict]) -> Rewrite | None:
    # ---- 1. which object is the reference (the pipe) and how many are there
    refs = {_topic(c["m"].groupdict().get("ref") or c["m"].groupdict().get("ref2")) for c in clauses} - {None}
    rest, rest_text = _rest_scene(text, [c["span"] for c in clauses])
    if _LEFTOVER.search(rest_text):                  # a position phrase we did not understand is left over: never rewrite around it (it would vanish)
        return None
    want = rest.want if rest else {}
    if len(refs) > 1:
        return _fail(text, "Only one kind of reference object (for example the pipe) is supported in one sentence.")
    ref_topic = next(iter(refs), None)
    ref_surface = next((c["m"].groupdict().get("ref") or c["m"].groupdict().get("ref2") for c in clauses
                        if _topic(c["m"].groupdict().get("ref") or c["m"].groupdict().get("ref2"))), None)
    if ref_topic is None:                            # 'between them': the one other object kind asked for exactly twice
        ent_topics = {_topic(c["m"].groupdict().get("ent")) for c in clauses} - {None}
        twos = [t for t, (lo, hi) in want.items() if t not in ent_topics and lo == hi == 2]
        ref_topic = twos[0] if len(twos) == 1 else None
        if ref_topic is None and not any(c["kind"] == "btw" for c in clauses):       # "3 pipes, 2 enemies before the first and 1 after the last": the one other exact object
            cands = [t for t, (lo, hi) in want.items() if t not in ent_topics and lo == hi]
            ref_topic = cands[0] if len(cands) == 1 else None
    if ref_topic is None:
        return None if any(c["kind"] == "btw" for c in clauses) else _fail(
            text, "After 'the last' / 'the first' say what it is (for example 'after the last pipe').")
    ref_surface = _surface(text, ref_topic) or (ref_surface if _topic(ref_surface) == ref_topic else None) or ref_topic
    n_ref = _exact(want, ref_topic)
    if n_ref is None:
        return _fail(text, f"Say exactly how many {ref_topic}s you want, in the same sentence (for example '3 {ref_topic}s'), so I can place things before the first and after the last.")

    # ---- 2. every clause fills a slot of an entity: 0 = before pipe 1, i = between pipe i and i+1, n = after the last pipe
    ents: dict[str, dict] = {}
    last_ent = None
    adjacent = False
    for c in clauses:
        g, kind = c["m"].groupdict(), c["kind"]
        ent_s = g.get("ent") or last_ent or _noun_before(text[:c["span"][0]], ref_topic)
        if ent_s is None:
            return _fail(text, "I could not tell what to put before / after the pipe: say for example '3 enemies before the first pipe'.")
        last_ent = ent_s
        et = _topic(ent_s)
        if et is None:
            return None
        if et == ref_topic:
            return _fail(text, f"'{ent_s}' cannot be placed before or after itself.")
        e = ents.setdefault(et, {"surface": ent_s, "slots": {}, "ord_before": 0, "ord_after": None, "rest": [], "first_between": None, "n_clauses": 0, "cut": None})
        e["n_clauses"] += 1
        if kind == "each":                                                 # "1 enemy before each pipe", "2 enemies between each pair of pipes"
            if g.get("rel") in ("before", "after"):
                rng = range(0, n_ref) if g["rel"] == "before" else range(1, n_ref + 1)
                if g.get("sub"):                                               # "before each of the first three pipes" / "after each of the last two pipes"
                    kk = _num(g["k"])
                    if kk > n_ref:
                        return _fail(text, f"There are only {n_ref} {ref_surface}: I cannot use the {g['sub']} {kk}.")
                    pipes_sel = range(1, kk + 1) if g["sub"] == "first" else range(n_ref - kk + 1, n_ref + 1)       # the chosen pipes, numbered 1..n
                    rng = [p - 1 if g["rel"] == "before" else p for p in pipes_sel]
            else:
                if n_ref < 2:
                    return _fail(text, f"'Between each pair' needs at least two {ref_surface}.")
                rng = range(1, n_ref)
            for sl in rng:
                e["slots"][sl] = e["slots"].get(sl, 0) + _num(g["q"])
            continue
        if kind == "btw" or (kind == "ord" and g.get("o1")):
            if g.get("fs") or g.get("o1"):
                o1, o2 = _ORD[g["o1"]], (n_ref if g["o2"] == "last" else _ORD[g["o2"]])
                if o2 != o1 + 1:
                    return _fail(text, "Between needs two neighbouring pipes, for example 'between the first and second pipe'.")
                if n_ref < o2:
                    return _fail(text, f"There is no {g['o2']} {ref_topic} when only {n_ref} are asked for.")
                slot = o1
            elif g.get("ft"):                                              # 'between the first two / the last two pipes'
                if n_ref < 2:
                    return _fail(text, f"'Between the {g['ft']}' needs at least two {ref_surface}.")
                slot = 1 if g["ft"].startswith("first") else n_ref - 1
            else:                                                          # 'between them / the pipes': exactly two reference objects
                if n_ref != 2:
                    return _fail(text, f"'Between' needs exactly two {ref_surface}: say '2 {ref_surface}' (for 3 or more, say between which two, for example 'between the first and second').")
                slot = 1
            if kind == "ord":
                if g["ord"] != "first":
                    return _fail(text, "For 'between' I understand 'the first enemy between the first and second pipe' (the leftmost enemy); say a number for the others.")
                e["first_between"] = slot
                e["slots"][slot] = e["slots"].get(slot, 0) + 1
            elif g["q"].startswith(("all", "both")):                                 # "all the coins between the pipes": every one of them, the total comes from the rest of the sentence
                e.setdefault("all", []).append(slot)
            else:
                e["slots"][slot] = e["slots"].get(slot, 0) + _num(g["q"])
            continue
        k_ref = n_ref if g["which"] == "last" else _ORD[g["which"]]          # which reference object: the k-th pipe (1-based)
        if k_ref > n_ref:
            return _fail(text, f"There is no {g['which']} {ref_topic}: only {n_ref} {'is' if n_ref == 1 else 'are'} asked for.")
        slot = k_ref - 1 if g["rel"] == "before" else k_ref                  # before pipe k = the gap directly in front of it; after pipe k = directly behind it
        if (g["rel"] == "before" and k_ref != 1) or (g["rel"] == "after" and k_ref != n_ref):
            adjacent = True                                                  # not the two unambiguous ends: said to the user
            e["cut"] = (g["rel"], k_ref)                                     # an interior cut: a leftover goes to the OTHER side of that pipe
        if kind == "ord" and slot not in (0, n_ref):
            return _fail(text, f"Numbered {e['surface']} ('the first', 'the second' ...) can only be placed before the first {ref_topic}, after the last {ref_topic} or "
                               f"between two of them. For other places say how many, for example '2 {e['surface']} before the third {ref_topic}'.")
        if kind == "num":
            e["slots"][slot] = e["slots"].get(slot, 0) + _num(g["q"])
        elif kind in ("all", "allthe"):
            e.setdefault("all", []).append(slot)
        elif kind == "rest":
            e["rest"].append(slot)
        else:                                        # ordinal: enemies are numbered left to right
            k = LAST if g["ord"] == "last" else _ORD[g["ord"]]
            if slot == 0:
                e["ord_before"] = max(e["ord_before"], k)
            else:
                e["ord_after"] = k if e["ord_after"] is None else min(e["ord_after"], k)

    # ---- 3. resolve the counts of each entity (needs the exact total whenever a clause is relative: all / rest / ordinal-after)
    first_items = {}                                 # slot -> list of "N surface"
    mid_items, warns = [], ["POSITION_PLANNED", f"POSITION_REF:{ref_topic}"]     # the marker tells the verifier which object the others are placed against
    if adjacent:
        warns.append("POSITION_ADJACENT")
    for et, e in ents.items():
        total = _exact(want, et)
        if total is None and et in want:
            return _fail(text, f"Use an exact number for the {e['surface']} (not a vague word) when you say where they go.")
        slots = dict(e["slots"])
        needs_total = bool(e.get("all") or e["rest"] or e["ord_after"] is not None or e["ord_before"] == LAST)
        if needs_total and total is None:
            return _fail(text, f"Say how many {e['surface']} there are in total (for example '4 {e['surface']}'), so I can tell which ones are 'all', 'the rest' or 'the second'.")
        if e["ord_before"] == LAST:
            e["ord_before"] = total                                  # "the last enemy before the first pipe": the rightmost one, so all of them are
        if e["ord_after"] == LAST:
            e["ord_after"] = total                                   # "the last enemy after the last pipe": only the rightmost one is certain
        for slot in e.get("all", []):
            slots[slot] = slots.get(slot, 0) + total
        if e["ord_before"]:
            slots[0] = max(slots.get(0, 0), e["ord_before"])
        if e["ord_after"] is not None:
            if total < e["ord_after"]:
                return _fail(text, f"The {e['ord_after']}th {e['surface']} cannot be after the last {ref_topic}: only {total} {e['surface']} in total.")
            slots[n_ref] = total - e["ord_after"] + 1               # enemies are numbered left to right: #j and everything right of it
        if e["first_between"] is not None and slots.get(0, 0) > 0:
            return _fail(text, f"The first {e['surface']} is between the {ref_topic}s, so none can be before the first {ref_topic}.")
        if len(e["rest"]) > 1:
            return _fail(text, f"'The rest' is used twice for the {e['surface']}: say how many go where.")
        if e["rest"]:
            slots[e["rest"][0]] = slots.get(e["rest"][0], 0) + total - sum(slots.values())
            if slots[e["rest"][0]] < 0:
                return _fail(text, f"That is more {e['surface']} than the total of {total}.")
        used = sum(slots.values())
        mid = (total if total is not None else used) - used
        if mid < 0:
            if e["ord_before"] or e["ord_after"] is not None:
                return _fail(text, f"The numbered {e['surface']} contradict each other: they are counted from the left, so the ones before the first {ref_topic} "
                                   f"and the ones after the last {ref_topic} would be {used} but there are only {total}.")
            return _fail(text, f"That places {used} {e['surface']}, but the total is only {total}.")
        interior = any(0 < sl < n_ref and k for sl, k in slots.items())
        if mid and interior and e["n_clauses"] == 1 and e["cut"]:           # "5 enemies, 2 before the third pipe": exactly 2 are before it, so the other 3 are on the other side
            rel, k_cut = e["cut"]
            rest_slot = k_cut if rel == "before" else k_cut - 1             # before pipe k -> directly behind pipe k;  after pipe k -> directly in front of pipe k
            slots[rest_slot] = slots.get(rest_slot, 0) + mid
            mid = 0
            warns.append("POSITION_REST")
        if mid and any(0 < sl < n_ref and k for sl, k in slots.items()):     # a leftover next to a 'between' has no defined place: ask, never guess
            return _fail(text, f"{used} {e['surface']} are placed between the {ref_topic}s but {total} in total: say where the other {mid} go, or use the same number.")
        for slot, k in slots.items():
            if k:
                first_items.setdefault(slot, []).append(_phrase(k, e["surface"]))
        if mid:
            mid_items.append(_phrase(mid, e["surface"]))
            warns.append("POSITION_MIDDLE")
    other = [_phrase(int(lo), t) for t, (lo, hi) in want.items() if t not in ents and t != ref_topic and lo == hi]

    # ---- 4. slots -> ordered scenes: [slot 0 items] pipe [slot 1 items] pipe ... [slot n items]; consecutive pipes share a scene
    segs: list[list] = []                            # ["pipes", count] or ["items", [text, ...]]
    pend = 0
    for i in range(n_ref + 1):
        if i > 0:
            pend += 1
        if first_items.get(i):
            if pend:
                segs.append(["pipes", pend])
                pend = 0
            segs.append(["items", first_items[i]])
    if pend:
        segs.append(["pipes", pend])
    biggest = max((s for s in segs if s[0] == "pipes"), key=lambda s: s[1], default=None)
    forbid = "".join(f" and no {t}" for t in (rest.forbid if rest else []))
    scenes = []
    for s in segs:
        if s[0] == "pipes":
            extra = (mid_items + other) if s is biggest else []
            scenes.append(" and ".join([_phrase(s[1], ref_surface)] + extra))
        else:
            scenes.append(" and ".join(s[1]))
    return Rewrite(" then ".join(x + forbid for x in scenes), warns)


def _surface(text: str, topic: str) -> str | None:
    """The noun phrase the user typed for `topic` (so the rewritten sentence uses their own words, plural or not)."""
    toks = N._tokens(text)
    spans, _ = N._match_nouns(toks)
    return next((" ".join(toks[a:b]) for a, b, t, *_ in spans if t == topic), None)
