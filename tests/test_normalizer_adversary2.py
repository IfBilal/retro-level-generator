"""Regression tests for reports/audit2/ADVERSARY2.md (570 invented prompts, about 22% disagreed): the fixed groups, plus the rule that
what the parser cannot follow is REFUSED or REPORTED, never silently misread."""
import pytest

from text2mario.app.service import explain_warning, validate_prompt
from text2mario.generate.adherence import check_feasible
from text2mario.text.normalizer import normalize


def forbids(text):
    return {t for sc in normalize(text).scenes for t in sc.forbid}


@pytest.mark.parametrize("text,topic", [("w/o pipes", "pipe"), ("sans pipes", "pipe"), ("other than pipes", "pipe"), ("don't use cannons", "cannon"),
                                        ("stay away from pipes", "pipe"), ("ban the enemies", "enemy"), ("without a single pipe", "pipe"),
                                        ("not one pipe", "pipe"), ("3 coins, but not pipes", "pipe"), ("I'd rather not have enemies", "enemy"),
                                        ("neither pipes nor coins", "pipe")])
def test_more_ways_of_saying_no(text, topic):
    assert topic in forbids(text)


@pytest.mark.parametrize("text", ["not many coins", "everything but pipes", "3 pipes with 2 goombas each", "at most 2 pipes", "2 or 3 pipes",
                                  "at least 3 coins", "up to 4 enemies"])
def test_phrases_that_change_the_meaning_of_a_number_are_refused(text):
    with pytest.raises(ValueError, match="exact amounts"):
        check_feasible(normalize(text), 48)


def test_unknown_words_are_reported_not_dropped():
    n = normalize("two pipes and a banana")
    assert any(w.startswith("UNKNOWN_WORDS:") and "banana" in w for w in n.warnings)
    assert "banana" in explain_warning(next(w for w in n.warnings if w.startswith("UNKNOWN_WORDS")))


def test_a_one_edit_typo_is_read_visibly_and_amounts_stay_with_their_words():
    n = normalize("two pipez and 3 coinz")
    assert [s.want for s in n.scenes] == [{"pipe": [2, 2], "coin": [3, 3]}] and "TYPO:pipez>pipe" in n.warnings
    assert "I read 'pipez' as 'pipe'" in explain_warning("TYPO:pipez>pipe")
    n = normalize("pipes 3 and enemies 2")                                            # 'noun number' form: each number belongs to the word before it
    assert [s.want for s in n.scenes] == [{"pipe": [3, 3], "enemy": [2, 2]}]
    n = normalize("4 pipes: 2 coins before pipe 1, 1 enemy between pipe 3 and pipe 4")  # a colon after an amount starts the list
    assert [s.want for s in n.scenes] == [{"coin": [2, 2]}, {"pipe": [3, 3]}, {"enemy": [1, 1]}, {"pipe": [1, 1]}]


def test_a_clean_sentence_has_no_unknown_word_warning():
    assert not any(w.startswith("UNKNOWN_WORDS") for w in normalize("full floor with two pipes and a few enemies").warnings)


@pytest.mark.parametrize("text,n", [("a goomba and a koopa", 2), ("2 pipes and 3 tubes", 5)])
def test_different_words_for_the_same_object_add_up(text, n):
    sc = normalize(text).scenes[0]
    assert next(iter(sc.want.values())) == [n, n]
    ambiguous = n > 2                                                                # '2 pipes and 3 tubes' might be a restatement: said; 'a goomba and a koopa' is plainly 1 + 1: no false alarm
    assert ("DUPLICATE_TOPIC" in normalize(text).warnings) == ambiguous


def test_colon_lists_with_words_and_equals_signs():
    assert normalize("pipes: three, coins: two").scenes[0].want == {"pipe": [3, 3], "coin": [2, 2]}
    assert normalize("pipes = 3, coins = 2").scenes[0].want == {"pipe": [3, 3], "coin": [2, 2]}
    assert normalize("hard: 3 goombas").scenes[0].want == {"enemy": [3, 3]}


def test_thousands_separator_is_not_zero_and_decimal_commas_are_refused():
    assert normalize("2,000 coins").scenes[0].want == {"coin": [2000, 2000]}     # was: no coins
    assert not validate_prompt("2,5 pipes")[0]


def test_world_numbers_are_not_ranges():
    assert validate_prompt("world 1-1 with two pipes")[0]


def test_absurd_digit_strings_do_not_crash_the_parser():
    normalize("9" * 5000 + " pipes")                                          # was ValueError: Exceeds the limit (4300 digits)


def test_bare_plural_default_is_visible():
    assert "BARE_PLURAL_DEFAULT" in normalize("stairs up").warnings
