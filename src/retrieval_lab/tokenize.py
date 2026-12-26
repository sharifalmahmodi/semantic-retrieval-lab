"""Tokenization and light normalization shared by indexing and querying.

English behaviour is unchanged from 1.0.0 (accent folding, small suffix
stemmer, English stopwords). 1.1.0 adds Arabic, which 1.0.0 silently deleted
(``encode("ascii", "ignore")`` made every Arabic query abstain): Arabic
letters are kept, diacritics/tatweel are stripped, alef/ya/ta-marbuta
variants are folded, common Arabic stopwords are dropped, and the Latin
stemmer is never applied to Arabic tokens. Arabic morphology beyond that
(root stemming) is deliberately out of scope and is
measured, not claimed, in docs/arabic-benchmark.json.
"""
from __future__ import annotations
import re
import unicodedata

# Latin token shape is exactly the 1.0.0 shape (keeps node.js, c++, e-mail);
# the second alternative keeps Arabic words and Arabic-Indic digits.
_TOKEN = re.compile(r"[a-z0-9][a-z0-9+#.\-]*|[\u0621-\u064a\u0660-\u0669\u0671-\u06d3]+")
_STOP = frozenset(
    "a an the and or of to in for on with at by from is are was were be been "
    "it its this that these those as into over under who whom we you they he she "
    "our your their will would can could should have has had do does did not no yes".split()
)
# Stored already folded (see _fold_arabic): ة->ه, ى->ي, إ/أ/آ->ا.
_STOP_AR = frozenset(
    "في من الي علي عن ان ما لا لم لن هو هي كان كانت يكون تكون هذا هذه ذلك تلك "
    "بين عند بعد قبل لدي لدى غير كل ايضا كما لكن بل او ثم حتى اذا لو قد لقد "
    "مع دون نحو عبر ضمن خلال امام خلف فوق تحت اما انما حيث بينما".split()
)
_ARABIC_FOLD = str.maketrans({
    "\u0625": "\u0627", "\u0623": "\u0627", "\u0622": "\u0627", "\u0671": "\u0627",
    "\u0649": "\u064a", "\u0629": "\u0647", "\u0624": "\u0648", "\u0626": "\u064a",
    "\u0640": "",  # tatweel
})

def _is_arabic(token: str) -> bool:
    return any("\u0621" <= ch <= "\u06d3" for ch in token)

def _stem(word: str) -> str:
    """Very small suffix stemmer: enough to match build/building/builds."""
    for suffix in ("ing", "edly", "ed", "es", "s"):
        if len(word) > len(suffix) + 3 and word.endswith(suffix):
            return word[: -len(suffix)]
    return word

def _stem_ar(word: str) -> str:
    """Conservative Arabic light stemming: strip definite-article/clitic
    prefixes and common suffixes when at least 3 letters remain. This is
    not root stemming; its measured effect is in docs/arabic-benchmark.json."""
    for prefix in ("وال", "فال", "بال", "كال", "لل", "ال"):
        if word.startswith(prefix) and len(word) - len(prefix) >= 3:
            word = word[len(prefix):]
            break
    else:
        if len(word) > 4 and word[0] in "وفبل":
            word = word[1:]
    for suffix in ("هما", "كما", "ها", "هم", "هن", "كم", "كن", "نا", "ني",
                   "ات", "ون", "ين", "ان", "يه", "ه", "ي"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)]
    return word

def tokenize(text: str) -> list[str]:
    if not isinstance(text, str):
        raise TypeError(f"text must be str, got {type(text).__name__}")
    decomposed = unicodedata.normalize("NFKD", text)
    # Drop combining marks: Latin accents and Arabic harakat alike.
    unmarked = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    normalized = unmarked.translate(_ARABIC_FOLD).lower()
    tokens = []
    for raw in _TOKEN.findall(normalized):
        token = raw.strip(".-")
        if not token:
            continue
        if _is_arabic(token):
            if token not in _STOP_AR:
                tokens.append(_stem_ar(token))
        elif token not in _STOP:
            tokens.append(_stem(token))
    return tokens
