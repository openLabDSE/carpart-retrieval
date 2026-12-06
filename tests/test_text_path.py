"""Text path: part-number extraction and whole-word brand matching (2026-11-29 fixes)."""
import pytest

from pipeline.brand_matcher import BrandMatcher, contains_word
from pipeline.part_number import extract_part_number


@pytest.mark.parametrize("text,expected", [
    ("Part No: W712/80", "W712/80"),
    ("OIL FILTER 90915-YZZE1 JAPAN", "90915-YZZE1"),
    ("129150-35152", "129150-35152"),
    ("K-619", "K-619"),
    ("FL-820S", "FL-820S"),
    ("L30007", "L30007"),
    ("51748", "51748"),
    ("BP1234", "BP1234"),
])
def test_extract_part_number_finds(text, expected):
    assert extract_part_number(text) == expected


@pytest.mark.parametrize("text", ["", None, "OIL FILTER", "made in japan", "1458"])
def test_extract_part_number_none(text):
    assert extract_part_number(text) is None


@pytest.mark.parametrize("text,phrase,hit", [
    ("brake plate", "ate", False),
    ("totally fine", "total", False),
    ("re3 label", "e3", False),
    ("ate brake pads", "ate", True),
    ("bosch0986424720", "bosch", True),
    ("k&n air filter", "k&n", True),
])
def test_contains_word(text, phrase, hit):
    assert contains_word(text, phrase) is hit


def test_brand_matcher_ignores_embedded_alias():
    m = BrandMatcher()
    assert m.match("investigates") is None  # 'gates' glued inside a word
    assert m.match("GATES belts") == "Gates"
