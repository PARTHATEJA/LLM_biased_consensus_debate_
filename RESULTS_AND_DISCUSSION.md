# Results and discussion

## Execution status

No hosted-model experiment has been run. The user authorized proceeding with paid experiments, but no provider API key is configured in the current environment. Therefore there are no empirical four-arm comparisons, model outcomes, generated LLM result CSVs, or comparison plots to report yet.

The original theory simulator was run with 11 agents, 2 states, 20 trials, 1,000 steps, and 500 burn-in steps. It generated `results/theory-pilot/theory_phase_N11_Q2.pdf` and `results/theory-pilot/simulation_phase_N11_Q2.pdf`. These validate the original API-free simulation path and do not evaluate the new prompt mechanisms.

The API-free checks exercise mechanism calculations and all four prompt configurations with a mocked provider. These are implementation checks, not experimental evidence that either intervention improves decision quality or preserves useful minority arguments in real model debates.

## Planned comparison

| Arm | Adaptive conformity | Minority protection | Calls per trial |
|---|---:|---:|---:|
| Baseline | Off | Off | agents × rounds |
| Adaptive | On | Off | agents × rounds |
| Minority | Off | On | agents × rounds |
| Combined | On | On | agents × rounds |

Keep dataset, model, initial conditions, agent count, rounds, temperature, and seeds matched. For 11 agents, 6 rounds, 10 trials, one task, and one model, the four arms require at least 2,640 completion calls, excluding retries. A broader pilot across the two synthetic tasks doubles that count. The paper sweep dimensions imply 660,000 nominal calls for one task pair as encoded in `scripts/run_synthetic.sh`; costs cannot be estimated reliably without current provider pricing and observed token usage.

## Interpretation limits

The default evidence evaluator uses lexical proxies, not grounded fact verification. The provider model can ignore prompt instructions. Minority labels depend on successful option parsing, so malformed/ambiguous responses reduce the valid denominator and must be reported. Accuracy is unavailable for the current synthetic and gender-bias data as encoded. Consensus alone is not a success criterion; compare decision outcomes and diversity where valid labels exist. Judge accuracy can use the existing MT-Bench human preference data.

## Claims supported at this stage

The code now contains independently enabled prompt mechanisms and records diagnostic fields for analysis. No claim about accuracy, consensus improvement, bias reduction, minority survival improvement, or cost effectiveness is supported until matched API runs have been completed and analyzed.
