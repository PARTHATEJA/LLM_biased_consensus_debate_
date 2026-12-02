import asyncio
import runpy
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[1]


class SyntheticGenerationIntegrationTests(unittest.TestCase):
    def test_four_mechanism_configurations_run_with_mock_provider(self):
        observed_prompts = []
        observed_message_keys = []

        async def fake_generate(context, model, temperature, top_p, **kwargs):
            observed_message_keys.extend(set(message) for message in context)
            observed_prompts.append("\n".join(str(message.get("content", "")) for message in context))
            # Round one: two O opinions and one I; round two: deterministic O updates.
            call = len(observed_prompts) - 1
            return ("O because evidence supports the option." if call % 3 != 2
                    else "I because data supports the alternative.")

        configurations = [
            (),
            ("--adaptive-conformity",),
            ("--minority-protection",),
            ("--adaptive-conformity", "--minority-protection"),
        ]
        original_argv = sys.argv[:]
        try:
            sys.argv = [
                str(REPO_ROOT / "experiments" / "synthetic" / "generate.py"),
                "--task", "synthetic", "--model", "gpt-4.1-nano-2025-04-14",
                "--rounds", "2", "--temperature", "10", "--h", "0",
                "--agents", "3", "--option", "O", "--memory", "1",
                "--cot", "0", "--topp", "10", "--iter", "1",
                "--sparse", "100", "--conf", "0", "--syc", "0", "--reason", "1",
            ]
            namespace = runpy.run_path(
                str(REPO_ROOT / "experiments" / "synthetic" / "generate.py"),
                run_name="integration_test",
            )
            runner_globals = namespace["run_single_iteration"].__globals__
            runner_globals["async_generate_answer"] = fake_generate

            async def fake_gather(*tasks, return_exceptions=False):
                values = []
                for task in tasks:
                    try:
                        task.send(None)
                    except StopIteration as completed:
                        values.append(completed.value)
                return values

            records_by_config = []
            with patch.object(asyncio, "create_task", side_effect=lambda coro: coro), patch.object(
                asyncio, "gather", fake_gather
            ):
                for flags in configurations:
                    config = runner_globals["args"]
                    config.adaptive_conformity = "--adaptive-conformity" in flags
                    config.minority_protection = "--minority-protection" in flags
                    coroutine = runner_globals["run_single_iteration"](0, config)
                    try:
                        coroutine.send(None)
                    except StopIteration as completed:
                        records_by_config.append(completed.value)

            self.assertTrue(all(len(records) == 6 for records in records_by_config))
            self.assertIn("Evidence-adaptive peer influence", "\n".join(observed_prompts))
            self.assertIn("Minority reconsideration", "\n".join(observed_prompts))
            self.assertTrue(all(keys <= {"role", "content"} for keys in observed_message_keys))
            combined = records_by_config[-1]
            self.assertTrue(all(row["adaptive_conformity"] for row in combined))
            self.assertTrue(all(row["minority_protection"] for row in combined))
            self.assertTrue(any(row["advocacy_presented"] for row in combined))
        finally:
            sys.argv = original_argv


if __name__ == "__main__":
    unittest.main()
