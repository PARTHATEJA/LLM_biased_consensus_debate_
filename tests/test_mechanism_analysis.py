import tempfile
import unittest
from pathlib import Path

import pandas as pd

from analysis.mechanisms import summarize_files


class MechanismAnalysisTests(unittest.TestCase):
    def test_summary_computes_consensus_diversity_and_minority_survival(self):
        rows = []
        for round_index, choices in [(0, ["O", "O", "I"]), (1, ["O", "O", "O"])]:
            for agent, choice in enumerate(choices):
                rows.append({
                    "round": round_index, "agents": agent, "parsed_choice": choice,
                    "adaptive_conformity": False, "minority_protection": True,
                    "minority_choices": '["I"]' if round_index == 0 else "[]",
                    "evidence_quality": None,
                })
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "trial.csv"
            pd.DataFrame(rows).to_csv(path, index=False)
            summary, consensus_time, _, transitions = summarize_files([path])

        self.assertEqual(summary.loc[summary["round"] == 0, "consensus_rate"].iloc[0], 0.0)
        self.assertEqual(summary.loc[summary["round"] == 1, "consensus_rate"].iloc[0], 1.0)
        self.assertGreater(summary.loc[summary["round"] == 0, "mean_diversity"].iloc[0], 0.0)
        self.assertEqual(transitions["minority_survival_rate"].iloc[0], 0.0)
        self.assertEqual(consensus_time["consensus_time_mean"].iloc[0], 1.0)


if __name__ == "__main__":
    unittest.main()
