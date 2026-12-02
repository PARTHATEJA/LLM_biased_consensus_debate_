"""Composable prompt mechanisms used by the synthetic debate pipeline."""

import math
import re

from .evidence_evaluator import get_evaluator


def parse_binary_choice(text: str, labels=("O", "I")) -> str | None:
    value = str(text or "").strip()
    if not value:
        return None
    found = re.findall(r"(?<![A-Za-z])(" + "|".join(map(re.escape, labels)) + r")(?![A-Za-z])", value)
    if not found:
        return None
    return found[-1]


def adaptive_peer_context(peer_answers, max_influence=0.7, evaluator_name="heuristic"):
    """Select highest-quality peer messages up to lambda * peer count.

    lambda_i = lambda_max * mean(peer evidence quality). Selecting the top
    ceil(lambda_i * n) messages makes the parameter affect actual exposure.
    """
    if not 0.0 <= max_influence <= 1.0:
        raise ValueError("max_influence must be between 0 and 1")
    evaluator = get_evaluator(evaluator_name)
    scored = [(str(answer), evaluator.evaluate(answer)) for answer in peer_answers]
    mean_quality = sum(score.quality for _, score in scored) / len(scored) if scored else 0.0
    influence = max_influence * mean_quality
    keep = min(len(scored), math.ceil(influence * len(scored)))
    selected = sorted(enumerate(scored), key=lambda item: (-item[1][1].quality, item[0]))[:keep]
    selected.sort(key=lambda item: item[0])
    context = "\n".join(
        f"Peer argument (evidence quality {score.quality:.2f}/1): {answer}"
        for _, (answer, score) in selected
    )
    instruction = (
        f"Evidence-adaptive peer influence is {influence:.2f} (maximum {max_influence:.2f}). "
        "Independently assess the selected arguments; do not infer correctness from the number of agents agreeing. "
        "Change your answer only when the arguments provide a good reason."
    )
    return {"context": context, "instruction": instruction, "influence": influence,
            "mean_quality": mean_quality, "peer_scores": [score.to_dict() for _, score in scored],
            "selected_count": keep}
