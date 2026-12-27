"""Two rewrites of English that a model can be fine-tuned to write, and checks of whether a text follows them.

Pig Latin moves the consonants a word starts with to its end and adds "ay" ("string" -> "ingstray"); a word that
starts with a vowel gets "way" ("apple" -> "appleway"). Shouting is the same text in capitals. Both are exact rules,
so whether a generated word obeys them can be checked without a judge.
"""

from __future__ import annotations

import re
from collections import Counter

from .tokenizer import END

WORD = re.compile(r"[A-Za-z]+")
VOWELS = "aeiou"


def _onset(word):
    """How many letters the word's opening consonant cluster has ("qu" moves together; "y" opens as a consonant)."""
    lower = word.lower()
    i = 0
    while i < len(lower) and lower[i] not in VOWELS and not (lower[i] == "y" and i > 0):
        i += 2 if lower[i:i + 2] == "qu" else 1
    return min(i, len(lower))


def pig_word(word):
    cut = _onset(word)
    out = word + "way" if cut == 0 else word[cut:] + word[:cut] + "ay"
    if word.isupper() and len(word) > 1:
        return out.upper()
    return out.capitalize() if word[0].isupper() else out.lower()


def pig_latin(text):
    """English to Pig Latin, word by word; everything that is not a letter stays where it is."""
    return END.join(WORD.sub(lambda m: pig_word(m.group()), story) for story in text.split(END))


def shout(text):
    return END.join(story.upper() for story in text.split(END))


REWRITES = {"piglatin": pig_latin, "shout": shout}


def english_candidates(word):
    """Every English word this Pig Latin word could have come from (lower case); empty if it is not Pig Latin."""
    lower = word.lower()
    if not lower.endswith("ay") or len(lower) < 3:
        return []
    stem, found = lower[:-2], []
    if stem.endswith("w") and len(stem) > 1 and _onset(stem[:-1]) == 0:
        found.append(stem[:-1])                                           # "appleway" <- "apple"
    for size in range(1, len(stem) + 1):                                  # "ingstray" <- "str" + "ing"
        onset, rest = stem[-size:], stem[:-size]
        if _onset(onset + rest) == size:
            found.append(onset + rest)
    return found


def vocabulary(text, least=3):
    """The lower-case words that occur at least `least` times in an English text."""
    counts = Counter(w.lower() for w in WORD.findall(text.replace(END, " ")))
    return {w for w, c in counts.items() if c >= least}


def share_pig_latin(text, words):
    """The share of a text's words that are the Pig Latin of a word in `words`."""
    found = WORD.findall(text.replace(END, " "))
    if not found:
        return 0.0
    return sum(any(c in words for c in english_candidates(w)) for w in found) / len(found)


def share_shouted(text):
    """The share of a text's letters that are capitals."""
    letters = [c for c in text.replace(END, " ") if c.isalpha()]
    return sum(c.isupper() for c in letters) / len(letters) if letters else 0.0
