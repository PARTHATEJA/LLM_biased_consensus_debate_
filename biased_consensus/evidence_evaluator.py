"""Lightweight, replaceable evidence-quality evaluators for peer arguments.

The default evaluator is a transparent heuristic, not a fact checker. It scores
whether an answer contains a rationale, concrete support language, and no
obvious self-contradiction. Research runs should compare this with stronger
independent evaluators before making factual-quality claims.
"""

from dataclasses import asdict, dataclass
import re
from typing import Protocol


class EvidenceEvaluator(Protocol):
    def evaluate(self, text: str) -> "EvidenceScore": ...


@dataclass(frozen=True)
class EvidenceScore:
    relevance: float
    factual_support: float
    logical_consistency: float
    quality: float

    def to_dict(self):
        return asdict(self)


class HeuristicEvidenceEvaluator:
    """Score answer structure using reproducible lexical cues only."""

    SUPPORT_CUES = re.compile(
        r"\b(because|evidence|data|study|source|shows|demonstrates|according to|"
        r"therefore|since|for example|specifically|indicates)\b",
        re.IGNORECASE,
    )
    CONTRADICTIONS = (
        (re.compile(r"\b(always|never)\b", re.I), re.compile(r"\b(sometimes|often)\b", re.I)),
        (re.compile(r"\b(is|are)\b", re.I), re.compile(r"\b(is not|are not|isn't|aren't)\b", re.I)),
    )

    def evaluate(self, text: str) -> EvidenceScore:
        value = " ".join(str(text or "").split())
        if not value:
            return EvidenceScore(0.0, 0.0, 0.0, 0.0)
        words = re.findall(r"\b\w+\b", value)
        relevance = min(1.0, len(words) / 12.0)
        factual_support = min(1.0, len(self.SUPPORT_CUES.findall(value)) / 2.0)
        consistent = 0.0 if any(a.search(value) and b.search(value) for a, b in self.CONTRADICTIONS) else 1.0
        quality = (relevance + factual_support + consistent) / 3.0
        return EvidenceScore(relevance, factual_support, consistent, quality)


def get_evaluator(name: str = "heuristic") -> EvidenceEvaluator:
    if name == "heuristic":
        return HeuristicEvidenceEvaluator()
    raise ValueError(f"Unknown evidence evaluator {name!r}; available: heuristic")
