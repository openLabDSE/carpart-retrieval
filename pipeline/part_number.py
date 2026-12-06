"""Single source of truth for part-number normalisation.

Imported by both the service (image-search) and this research repo so
catalogue matching never has two implementations that can drift apart.
See docs/DATASET_SPEC.md §4.1.
"""
import re

_SEPARATOR_RE = re.compile(r"[\s\-/]+")

# OCR confusion classes. Applied only when matching, never when storing --
# a stored part_number must stay the value that was actually printed.
_CONFUSION_TABLE = str.maketrans({
    "O": "0",
    "I": "1",
    "L": "1",
    "S": "5",
    "B": "8",
})


def normalize_part_number(raw: str) -> str:
    """Canonical, storable form: uppercased, separators removed.

    '13000-K62-B00', '13000 K62 B00' and '13000K62B00' all normalise to
    '13000K62B00'.
    """
    if not raw:
        return ""
    return _SEPARATOR_RE.sub("", raw.strip().upper())


def part_number_match_key(raw: str) -> str:
    """Matching-only key: normalised form with OCR confusion classes collapsed.

    Never store this value -- it is deliberately lossy (e.g. '8' and 'B'
    become indistinguishable) and only safe for equality checks between
    two already-normalised numbers.
    """
    return normalize_part_number(raw).translate(_CONFUSION_TABLE)


def part_numbers_equivalent(a: str, b: str) -> bool:
    """True if two raw part numbers are the same part under OCR confusion."""
    return part_number_match_key(a) == part_number_match_key(b)


# Candidate shapes for a part number inside free OCR text. All are tried and the longest candidate wins.
_CANDIDATE_RES = (
    re.compile(r"\b[A-Z]{2,4}\d{2,5}[A-Z]?\b"),                  # BP1234, W712
    re.compile(r"\b[A-Z]{1,4}\d{2,4}[/-]\d{1,4}\b"),             # W712/80, BP-1234
    re.compile(r"\b\d{4,6}[A-Z]{1,4}\b"),                        # 12345ABC
    re.compile(r"\b(?=[A-Z0-9/-]*\d)[A-Z0-9]+(?:[-/][A-Z0-9]+)+\b"),  # 90915-YZZE1, 129150-35152, K-619, FL-820S
    re.compile(r"\b(?=[A-Z0-9]*\d)(?=[A-Z0-9]*[A-Z])[A-Z0-9]{5,}\b"),  # L30007, B1441, 13000K62B00
    re.compile(r"\b\d{5,10}\b"),                                 # 51748, 05281090
)


def extract_part_number(text: str) -> str | None:
    """Longest part-number-like token in OCR text, or None.

    Not a parser: it only finds one candidate. Numbers that OCR splits with spaces
    ('15208 31U00') are not joined. ponytail: widen or match tokens against the catalogue if recall matters.
    """
    if not text:
        return None
    found = [m for rx in _CANDIDATE_RES for m in rx.findall(text.upper())
             if len(normalize_part_number(m)) >= 4 and any(c.isdigit() for c in m)]
    return max(found, key=len) if found else None


def _demo():
    assert normalize_part_number("13000-K62-B00") == "13000K62B00"
    assert normalize_part_number("13000 K62 B00") == "13000K62B00"
    assert normalize_part_number("13000K62B00") == "13000K62B00"
    assert normalize_part_number("") == ""
    assert normalize_part_number(None) == ""
    assert part_numbers_equivalent("W712/80", "w712-80")
    assert part_numbers_equivalent("BOSCH-8", "BOSCH-B")  # 8/B confusion
    assert not part_numbers_equivalent("13000K62B00", "13000K62B01")
    assert extract_part_number("Part No: W712/80") == "W712/80"
    assert extract_part_number("OIL FILTER 90915-YZZE1 JAPAN") == "90915-YZZE1"
    assert extract_part_number("no digits here") is None
    print("part_number self-check OK")


if __name__ == "__main__":
    _demo()
