"""Tokenization and light normalization shared by indexing and querying."""
from __future__ import annotations
import re
import unicodedata

_TOKEN = re.compile(r"[a-z0-9][a-z0-9+#.\-]*")
_STOP = frozenset(
    "a an the and or of to in for on with at by from is are was were be been "
    "it its this that these those as into over under who whom we you they he she "
    "our your their will would can could should have has had do does did not no yes".split()
)

def _stem(word: str) -> str:
    """Very small suffix stemmer: enough to match build/building/builds."""
    for suffix in ("ing", "edly", "edly", "ed", "es", "s"):
        if len(word) > len(suffix) + 3 and word.endswith(suffix):
            return word[: -len(suffix)]
    return word

def tokenize(text: str) -> list[str]:
    normalized = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    tokens = []
    for raw in _TOKEN.findall(normalized.lower()):
        token = raw.strip(".-")
        if token and token not in _STOP:
            tokens.append(_stem(token))
    return tokens
