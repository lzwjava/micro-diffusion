"""Word -> class resolution: the "text encoder" of this model.

There is no CLIP here. The model is class-conditioned on the ten CIFAR-10 labels,
so a prompt is mapped to one of them: exact keyword hit first, then a synonym,
then a fuzzy match ("kittn" -> cat). We always report *how* the match was made so
the UI can be honest about it.
"""
from __future__ import annotations

import difflib
import re

from .data import CLASSES

SYNONYMS: dict[str, list[str]] = {
    "airplane": ["plane", "aircraft", "jet", "airliner", "aeroplane", "flight", "fighter", "747", "airbus"],
    "automobile": ["car", "auto", "sedan", "vehicle", "taxi", "cab", "sports car", "coupe", "racing"],
    "bird": ["parrot", "sparrow", "eagle", "owl", "pigeon", "crow", "duck", "chicken", "robin", "birdie"],
    "cat": ["kitten", "kitty", "pussycat", "tomcat", "meow", "persian", "tabby", "feline", "catto"],
    "deer": ["stag", "doe", "fawn", "elk", "moose", "reindeer", "antelope", "gazelle", "bambi"],
    "dog": ["puppy", "pup", "doggo", "hound", "retriever", "poodle", "corgi", "husky", "terrier", "woof"],
    "frog": ["toad", "ribbit", "amphibian", "bullfrog", "tree frog", "kermit"],
    "horse": ["pony", "stallion", "mare", "foal", "mustang", "colt", "equine", "unicorn"],
    "ship": ["boat", "vessel", "yacht", "sailboat", "steamer", "ferry", "cruise", "tanker", "canoe", "raft"],
    "truck": ["lorry", "pickup", "semi", "van", "tractor trailer", "dump truck", "fire truck", "trucker"],
}

# reverse index: lowercased token/phrase -> class id
_LOOKUP: dict[str, int] = {}
for _i, _name in enumerate(CLASSES):
    _LOOKUP[_name] = _i
    for _syn in SYNONYMS[_name]:
        _LOOKUP[_syn] = _i


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9 ]+", " ", text.lower()).strip()


def resolve(prompt: str) -> tuple[int, str, str]:
    """Map a free-form prompt to ``(class_id, class_name, method)``.

    ``method`` is one of ``class``, ``synonym``, ``fuzzy``, ``default``.
    """
    text = _norm(prompt)
    if not text:
        return 3, CLASSES[3], "default"

    # 1. exact class or synonym appearing anywhere in the prompt
    for phrase in sorted(_LOOKUP, key=len, reverse=True):
        if re.search(rf"\b{re.escape(phrase)}s?\b", text):
            cid = _LOOKUP[phrase]
            method = "class" if phrase == CLASSES[cid] else "synonym"
            return cid, CLASSES[cid], method

    # 2. fuzzy match on each word and the whole string (typos: "kittn", "hors")
    candidates = [text] + text.split()
    best, best_score = None, 0.0
    for word in candidates:
        for phrase, cid in _LOOKUP.items():
            score = difflib.SequenceMatcher(None, word, phrase).ratio()
            if score > best_score:
                best, best_score = cid, score
    if best is not None and best_score >= 0.72:
        return best, CLASSES[best], "fuzzy"

    return 3, CLASSES[3], "default"  # fall back to a cat; everyone likes cats


def classes_payload() -> list[dict]:
    """What the web UI renders as chips."""
    return [{"id": i, "name": name, "synonyms": SYNONYMS[name]} for i, name in enumerate(CLASSES)]


if __name__ == "__main__":
    for p in ["a cute cat", "kittn", "flying over the sea with a ship", "hors", "blorp", ""]:
        print(repr(p), "->", resolve(p))
