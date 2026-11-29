"""Generative fuzz for the plain-sentence parser: spec -> random wording (synonyms, number formats, adjectives, separators) -> parse -> compare with the spec.

The oracle is the SPEC (scenes of exact counts and prohibitions), never the parser.  Wording uses every train AND held-out synonym of data/prompts/lexicon.yaml,
digits or number words, 'a/an' for one, filler words, 'no X' / 'without X', and the scene separators the app documents.  A silent misreading (count replaced,
scene lost, prohibition dropped, synonym unknown) is a different spec after parsing.
"""
import random

import pytest

from text2mario.data import lexicon as lex
from text2mario.text.normalizer import normalize

TOPICS = ["enemy", "pipe", "coin", "cannon", "platform", "question block", "tower"]
NUMW = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"]
ADJ = ["", "", "", "big ", "green ", "shiny ", "little "]
LEAD = ["", "make ", "make me a level with ", "I want ", "please build ", "a level with "]
SEP = [", then ", " then ", ", followed by ", "; ", ", after that "]
L = lex.load()


def forms(topic):
    """[(singular, plural)] for the topic: canonical plus every train and held-out synonym that is NOT a mass noun."""
    from text2mario.captions.grammar import plural
    out = [(topic, plural(topic))]
    for sg, pl in L.train_nouns(topic) + L.heldout_nouns(topic):
        if sg != pl:
            out.append((sg, pl))
    return out


def phrase(rng, topic, n):
    sg, pl = rng.choice(forms(topic))
    q = "a" if (n == 1 and rng.random() < 0.3 and sg[0] not in "aeiou") else (str(n) if (rng.random() < 0.5 or n >= len(NUMW)) else NUMW[n])
    return f"{q} {rng.choice(ADJ)}{sg if n == 1 else pl}".replace("  ", " ")


def scene_text(rng, scene):
    items = [phrase(rng, t, n) for t, n in scene["want"].items()]
    items += [f"{rng.choice(['no', 'without', 'zero'])} {rng.choice(forms(t))[1]}" for t in scene["forbid"]]
    rng.shuffle(items)
    if len(items) > 1:
        return ", ".join(items[:-1]) + rng.choice([" and ", ", and "]) + items[-1]
    return items[0]


def make_spec(rng):
    pool = TOPICS[:]
    rng.shuffle(pool)
    n_scenes = rng.choice([1, 1, 2, 3])
    scenes = []
    for _ in range(n_scenes):
        k = rng.randint(1, 2)
        want = {pool.pop(): rng.randint(1, 8) for _ in range(min(k, len(pool)))}
        forbid = [pool.pop()] if (rng.random() < 0.25 and pool) else []
        scenes.append({"want": want, "forbid": forbid})
    return scenes


@pytest.mark.parametrize("seed", range(6))
def test_plain_sentence_roundtrip(seed):
    rng = random.Random(900 + seed)
    bad = []
    for _ in range(250):
        spec = make_spec(rng)
        sentence = rng.choice(LEAD) + rng.choice(SEP).join(scene_text(rng, s) for s in spec)
        n = normalize(sentence)
        got = [({t: v[0] for t, v in sc.want.items() if v[0] == v[1]}, sorted(sc.forbid)) for sc in n.scenes]
        exp = [(s["want"], sorted(s["forbid"])) for s in spec]
        if got != exp:
            bad.append((sentence, exp, got, n.warnings))
    assert not bad, f"{len(bad)} misreadings, first: {bad[0]}"
