import unittest

from biased_consensus.evidence_evaluator import HeuristicEvidenceEvaluator
from biased_consensus.mechanisms import adaptive_peer_context, parse_binary_choice
from biased_consensus.minority_protection import advocacy_text, identify_minority, minority_arguments


class EvidenceEvaluatorTests(unittest.TestCase):
    def test_quality_is_normalized_and_support_sensitive(self):
        evaluator = HeuristicEvidenceEvaluator()
        unsupported = evaluator.evaluate("Choose O.")
        supported = evaluator.evaluate("Choose O because the evidence and data support it.")
        self.assertGreaterEqual(supported.quality, unsupported.quality)
        self.assertTrue(0 <= supported.quality <= 1)
        self.assertGreater(supported.factual_support, unsupported.factual_support)

    def test_empty_and_contradictory_arguments_are_handled(self):
        evaluator = HeuristicEvidenceEvaluator()
        self.assertEqual(evaluator.evaluate("").quality, 0)
        self.assertEqual(evaluator.evaluate("Always true, but sometimes false.").logical_consistency, 0)


class AdaptiveConformityTests(unittest.TestCase):
    def test_influence_and_selected_context_are_quality_dependent(self):
        low = adaptive_peer_context(["O", "I"], max_influence=0.8)
        high = adaptive_peer_context(
            ["Choose O because evidence supports the option, and data demonstrates it."] * 2,
            max_influence=0.8,
        )
        self.assertLess(low["influence"], high["influence"])
        self.assertEqual(low["selected_count"], 1)
        self.assertEqual(high["selected_count"], 2)

    def test_choice_parser_rejects_missing_choice(self):
        self.assertEqual(parse_binary_choice("Answer: O", ("O", "I")), "O")
        self.assertIsNone(parse_binary_choice("uncertain", ("O", "I")))


class MinorityProtectionTests(unittest.TestCase):
    def test_actual_distribution_identifies_minority(self):
        result = identify_minority(["O", "O", "O", "I"], threshold=0.4)
        self.assertEqual(result["minority_choices"], ["I"])
        self.assertEqual(result["shares"]["I"], 0.25)

    def test_advocacy_retains_minority_arguments_without_forcing_acceptance(self):
        records = [
            {"parsed_choice": "I", "choice": "I because evidence supports it."},
            {"parsed_choice": "O", "choice": "O."},
        ]
        args = minority_arguments(records, ["I"])
        prompt = advocacy_text(args)
        self.assertIn(args[0], prompt)
        self.assertIn("not as a recommendation to accept", prompt)
        self.assertEqual(minority_arguments(records, []), [])


if __name__ == "__main__":
    unittest.main()
