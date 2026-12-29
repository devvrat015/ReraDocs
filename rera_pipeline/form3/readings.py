"""Several OCR readings of one page, written as one text.

The readings mostly agree, so sending each in full repeats the page four times.
Here the page is written once, and only where the readings differ are all
versions given: {the one most readings have ~ another ~ another}.
"""
from __future__ import annotations

import re
from collections import Counter
from difflib import SequenceMatcher

_LINE = "\n"


def combine(readings: list[str]) -> str:
    if len(readings) < 2:
        return readings[0] if readings else ""
    words = [_words(reading) for reading in readings]
    base = words[0]
    # For every other reading, which of its words stand where the first one's do.
    places = [list(range(len(base) + 1))]
    differs = [False] * (2 * len(base) + 1)     # even: the gap before word i // 2; odd: the word itself
    for other in words[1:]:
        place = [0] * (len(base) + 1)
        for kind, a, b, c, d in SequenceMatcher(None, base, other, autojunk=False).get_opcodes():
            for i in range(a, b):
                place[i] = c + (i - a if kind == "equal" else 0)
            place[b] = d
            if kind != "equal":
                for slot in range(2 * a + (a < b), 2 * b + (a == b)):
                    differs[slot] = True
        places.append(place)

    out: list[str] = []
    i = 0
    while i <= len(base):
        if not differs[2 * i] and (i == len(base) or not differs[2 * i + 1]):
            if i < len(base):
                out.append(base[i])
            i += 1
            continue
        end = i
        while end < len(base) and differs[2 * end + 1] or (end < len(base) and end > i and differs[2 * end]):
            end += 1
        versions = Counter()
        for reading, place in zip(words, places):
            start = place[i]
            if i and place is not places[0]:
                start = place[i - 1] + 1 if not differs[2 * i - 1] else place[i]
            versions[" ".join(reading[start:place[end]]).replace(_LINE, "/").strip()] += 1
        out.append(_versions(versions))
        if any(word == _LINE for word in base[i:end]):
            out.append(_LINE)
        if end == i:            # only words that the first reading lacks
            if i < len(base):
                out.append(base[i])
            end += 1
        i = end
    return re.sub(r" ?\n ?", "\n", " ".join(word for word in out if word)).strip()


def _words(text: str) -> list[str]:
    out: list[str] = []
    for line in text.splitlines():
        if line.strip():
            out += [*line.split(), _LINE]
    return out


def _versions(versions: Counter) -> str:
    """Differences in punctuation alone matter only in figures."""
    kept: dict[str, str] = {}
    for text, _ in versions.most_common():
        key = text if re.search(r"\d", text) else re.sub(r"\W", "", text).lower()
        kept.setdefault(key, text)
    shown = list(kept.values())
    return shown[0] if len(shown) == 1 else "{" + " ~ ".join(text or "-" for text in shown) + "}"
