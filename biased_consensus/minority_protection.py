"""Minority identification and explicit advocacy prompt construction."""

from collections import Counter
from typing import Iterable, Mapping


def identify_minority(choices: Iterable[str], threshold: float = 0.4) -> dict:
    """Return shares and minority labels whose share is below threshold.

    Only valid, non-empty choices contribute to the denominator. Ties at a
    threshold are not classified as minority. ``survival`` can be tracked by
    comparing minority labels across rounds.
    """
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be between 0 and 1")
    valid = [str(choice).strip() for choice in choices if str(choice or "").strip()]
    counts = Counter(valid)
    total = len(valid)
    shares = {choice: count / total for choice, count in counts.items()} if total else {}
    minority = sorted(choice for choice, share in shares.items() if share < threshold)
    return {"counts": dict(counts), "shares": shares, "minority_choices": minority, "n_valid": total}


def minority_arguments(records: Iterable[Mapping], minority_choices: Iterable[str]) -> list[str]:
    labels = set(minority_choices)
    return [
        str(row.get("choice", ""))
        for row in records
        if row.get("parsed_choice") in labels and row.get("choice")
    ]


def advocacy_text(arguments: Iterable[str]) -> str:
    items = list(arguments)
    if not items:
        return ""
    body = "\n".join(f"- {argument}" for argument in items)
    return (
        "Minority reconsideration: explicitly evaluate these arguments from less common "
        "positions. They are included for consideration, not as a recommendation to accept them.\n"
        f"{body}\nState whether this evidence changes your answer, and why."
    )
