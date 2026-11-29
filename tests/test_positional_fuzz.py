"""Generative fuzz test for the position grammar: layout -> random wording -> parse -> read the layout back -> compare.

The oracle never looks at how positional.py builds its scenes.  A layout is: n pipes and enemies per SLOT, where slot 0 = before pipe 1,
slot i = between pipe i and i+1, slot n = after the last pipe.  The sentence is written in many wordings; after normalize() the scenes are read
LEFT TO RIGHT and the layout is reconstructed from them (enemy-only scenes fill the slot after the pipes seen so far).  A misread (a count replaced,
a clause silently dropped, a pipe added, an enemy left 'somewhere') shows up as a different layout.
"""
import random

from text2mario.generate import adherence as A
from text2mario.text.normalizer import normalize

WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"]
ENTS = {"enemies": "enemy", "goombas": "goomba", "bad guys": "bad guy", "koopas": "koopa"}
PIPES = {"pipes": "pipe", "tubes": "tube", "warp pipes": "warp pipe"}
BEFORE = ["before", "in front of", "ahead of", "to the left of"]
AFTER = ["after", "behind", "past", "to the right of"]
LEADS = ["", "make ", "put ", "I want ", "please make ", "build a level with "]


def num(rng, n):
    return str(n) if (rng.random() < 0.5 or n >= len(WORDS)) else WORDS[n]


def ent(rng_ent, n):
    plural, single = rng_ent
    return single if n == 1 else plural


def read_back(norm):
    """(pipes, slots, total enemies, enemies inside multi-pipe scenes = not placed)."""
    slots, pipes, placed, total = [0], 0, 0, 0
    for sc in norm.scenes:
        p, e = sc.want.get("pipe", [0, 0])[0], sc.want.get("enemy", [0, 0])[0]
        total += e
        if p == 0:
            slots[-1] += e
            placed += e
            continue
        pipes += p
        slots += [0] * p                                   # every pipe opens the next slot
    return pipes, slots, total, total - placed


def build(rng, n, kind):
    """-> (sentence, expectation) or None when the combination makes no sense."""
    plural_e, single_e = rng.choice(list(ENTS.items()))
    pl, sg = rng.choice(list(PIPES.items()))
    E = (plural_e, single_e)
    lead, bef, aft = rng.choice(LEADS), rng.choice(BEFORE), rng.choice(AFTER)
    head = lambda total: f"{lead}{num(rng, n)} {sg if n == 1 else pl} and {num(rng, total)} {ent(E, total)}"   # noqa: E731
    ref = lambda which: f"the {which}" + rng.choice(["", f" {sg}"])                                              # noqa: E731  (reference noun sometimes omitted)
    if kind == "numeric":
        b, a = rng.randint(0, 3), rng.randint(0, 3)
        if b + a == 0:
            return None
        parts = []
        if b:
            parts.append(f"{num(rng, b)} {ent(E, b)} {bef} {ref('first')}")
        if a:
            parts.append(f"{num(rng, a)} {ent(E, a)} {aft} {ref('last')}")
        return f"{head(b + a)}, " + " and ".join(parts), {"n": n, "total": b + a, "B": b, "A": a}
    if kind == "all":
        total, side = rng.randint(1, 5), rng.choice(["before", "after"])
        rel = f"{bef} all the {pl}" if side == "before" else f"{aft} all the {pl}"
        return f"{head(total)}, all the {plural_e} {rel}", {"n": n, "total": total, "B": total if side == "before" else 0, "A": total if side == "after" else 0}
    if kind == "ordinal":
        total = rng.randint(2, 5)
        return (f"{head(total)}, the first {single_e} {bef} the first {sg} and the second {single_e} {aft} the last {sg}",
                {"n": n, "total": total, "B": 1, "A": total - 1})
    if kind == "each":
        if n < 2:
            return None
        k, side = rng.randint(1, 2), rng.choice(["before", "after"])
        return (f"{head(k * n)}, {num(rng, k)} {ent(E, k)} {side} each {sg}", {"n": n, "total": k * n, "each": (k, side)})
    if kind == "kth":
        if n < 3:
            return None
        k, rel = rng.randint(2, n - 1), rng.choice(["before", "after"])                 # an interior pipe: directly in front of it / behind it
        cnt, rest = rng.randint(1, 3), rng.randint(0, 3)
        ordw = ["first", "second", "third", "fourth", "fifth", "sixth"][k - 1]
        word = bef if rel == "before" else aft
        slot, rest_slot = (k - 1, k) if rel == "before" else (k, k - 1)
        exp = {"n": n, "total": cnt + rest, "slots": {slot: cnt, **({rest_slot: rest} if rest else {})}}
        return f"{head(cnt + rest)}, {num(rng, cnt)} {ent(E, cnt)} {word} the {ordw} {sg}", exp
    if kind == "between_after":
        if n < 2:
            return None
        a = rng.randint(1, 3)
        return (f"{head(1 + a)}, the first {single_e} between the first and second {sg} and the other {num(rng, a)} {ent(E, a)} {aft} the last {sg}",
                {"n": n, "total": 1 + a, "B": 0, "A": a, "between": (1, 1)})
    return None


def check(sent, exp):
    norm = normalize(sent)
    try:
        A.check_feasible(norm, 112)
    except ValueError:
        return "refused"                                   # said, not guessed: allowed (for example more parts than a 112-column level has windows)
    assert "POSITION_PLANNED" in norm.warnings, (sent, norm.warnings)
    pipes, slots, total, mid = read_back(norm)
    assert pipes == exp["n"], (sent, "pipes", pipes, slots)
    assert total == exp["total"], (sent, "enemies", total, slots)
    assert mid == 0, (sent, "enemies left 'somewhere'", slots)
    if "slots" in exp:                                                          # exact slot map (interior cuts): every other slot is empty
        want = [exp["slots"].get(i, 0) for i in range(exp["n"] + 1)]
        assert slots == want, (sent, slots, want)
        return "ok"
    if "each" in exp:
        k, side = exp["each"]
        body = slots[:-1] if side == "before" else slots[1:]
        assert body == [k] * exp["n"], (sent, slots)
        return "ok"
    assert slots[0] == exp["B"] and slots[-1] == exp["A"], (sent, slots, exp)
    if "between" in exp:
        i, k = exp["between"]
        assert slots[i] == k, (sent, slots)
    return "ok"


def test_fuzz_layout_roundtrip():
    rng = random.Random(20261129)
    ok = refused = 0
    kinds = ["numeric", "all", "ordinal", "each", "between_after", "kth"]
    for _ in range(3000):
        built = build(rng, rng.randint(1, 6), rng.choice(kinds))
        if built is None:
            continue
        r = check(*built)
        ok += r == "ok"
        refused += r == "refused"
    assert ok > 1500 and refused < ok, (ok, refused)       # the grammar must actually accept most of what it generates
