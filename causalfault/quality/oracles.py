"""Quality oracles Q. Deterministic only — no LLM judge (see RESEARCH_SPEC 8.5)."""

from __future__ import annotations

import re
import string
from collections import Counter

REFUSAL = "I cannot answer that."
_ARTICLES = re.compile(r"\b(a|an|the)\b")


def normalize(s: str) -> str:
    s = s.lower().replace(",", "")
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = _ARTICLES.sub(" ", s)
    return " ".join(s.split())


def token_f1(pred: str, gold: str) -> float:
    p, g = normalize(pred).split(), normalize(gold).split()
    if not p or not g:
        return float(p == g)
    common = Counter(p) & Counter(g)
    same = sum(common.values())
    if same == 0:
        return 0.0
    prec, rec = same / len(p), same / len(g)
    return 2 * prec * rec / (prec + rec)


def exact_match(pred: str, gold: str) -> float:
    return float(normalize(pred) == normalize(gold))


def contains_gold(pred: str, gold: str) -> float:
    return float(normalize(gold) in normalize(pred)) if normalize(gold) else 0.0


def citation_supported(pred: str, context: str) -> float:
    """1 if every content token of the answer occurs in the context the model saw."""
    toks = normalize(pred).split()
    ctx = set(normalize(context).split())
    return float(bool(toks) and all(t in ctx for t in toks))


def quality(pred: str, gold: str) -> float:
    """Headline Q in [0,1]: max of token-F1 and contains-gold (robust to verbose answers)."""
    if pred.strip() == REFUSAL:
        return 0.0
    return max(token_f1(pred, gold), contains_gold(pred, gold))
