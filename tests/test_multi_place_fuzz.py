"""Fuzz: several object kinds, each with its own exact count in its own place (before / between any two pipes / after), many wordings.

Oracle = the spec (object, slot, count).  The sentence is written from it; after normalize() the ordered scenes are read LEFT TO RIGHT and the
slot vector of every object kind is rebuilt (slot 0 = before pipe 1, slot i = between pipe i and i+1, slot n = after the last pipe).  A dropped,
moved or miscounted placement is a different vector.  Refusals are allowed only with a sentence (never a silent misreading).
"""
import random

from text2mario.generate import adherence as A
from text2mario.text.normalizer import normalize

ORDS = ["first", "second", "third", "fourth", "fifth", "sixth"]
DIG = ["1st", "2nd", "3rd", "4th", "5th", "6th"]
OBJ = {"coin": ("coin", "coins"), "enemy": ("enemy", "enemies"), "cannon": ("cannon", "cannons"), "question block": ("question block", "question blocks")}


def noun(o, n):
    return OBJ[o][0] if n == 1 else OBJ[o][1]


def place_words(rng, slot, n):
    """Wording for 'in slot `slot` of `n` pipes'."""
    if slot == 0:
        return rng.choice(["before the first pipe", "before the 1st pipe", "in front of the first pipe", "before pipe 1"])
    if slot == n:
        return rng.choice(["after the last pipe", f"after the {ORDS[n - 1]} pipe", f"after pipe {n}", "behind the last pipe"])
    a, b = slot, slot + 1
    return rng.choice([f"between the {ORDS[a - 1]} and {ORDS[b - 1]} pipe", f"between the {DIG[a - 1]} and {DIG[b - 1]} pipe",
                       f"between pipe {a} and pipe {b}", f"between pipes {a} and {b}", f"between the {ORDS[a - 1]} and the {ORDS[b - 1]} pipes"])


def read_back(norm):
    slots = {}
    slot, n = 0, 0
    for sc in norm.scenes:
        p = sc.want.get("pipe", [0, 0])[0]
        for o in OBJ:
            c = sc.want.get(o, [0, 0])[0]
            if c:
                slots.setdefault(o, {})[slot] = slots.get(o, {}).get(slot, 0) + c
        if p:
            n += p
            slot += p
    return n, slots


def test_multi_object_multi_place_roundtrip():
    rng = random.Random(77)
    ok = refused = 0
    for _ in range(1500):
        n = rng.randint(2, 6)
        k = rng.randint(2, 4)
        used, spec = set(), []
        while len(spec) < k:
            o, slot = rng.choice(list(OBJ)), rng.randint(0, n)
            if (o, slot) in used or (slot > 0 and slot < n and False):
                continue
            used.add((o, slot))
            spec.append((o, slot, rng.randint(1, 3)))
        parts = [f"{c} {noun(o, c)} {place_words(rng, s, n)}" for o, s, c in spec]
        rng.shuffle(parts)
        totals = {}
        for o, s, c in spec:
            totals[o] = totals.get(o, 0) + c
        head = f"{n} pipes, " + ", ".join(f"{t} {noun(o, t)}" for o, t in totals.items())
        sent = head + ", " + ", ".join(parts[:-1]) + (" and " if len(parts) > 1 else "") + parts[-1]
        norm = normalize(sent)
        try:
            A.check_feasible(norm, 112)
        except ValueError as e:
            assert str(e), sent
            refused += 1
            continue
        got_n, got = read_back(norm)
        want = {}
        for o, s, c in spec:
            want.setdefault(o, {})[s] = want.get(o, {}).get(s, 0) + c
        assert got_n == n and got == want, (sent, got_n, got, want)
        ok += 1
    assert ok > 900 and refused < ok, (ok, refused)
