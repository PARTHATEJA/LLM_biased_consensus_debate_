# Project architecture

## Original project

This repository implements the experiments for *Emergence of Biased Consensus in Multi-Agent LLM Debates*. It has two separate execution paths: stochastic hosted-model debates and a local finite-population/theory simulator. The LLM path stores one CSV trace per independent iteration; it does not call the local theory simulator.

## Repository map

- `biased_consensus/clients.py`: provider routing and async completions. OpenAI model IDs use the OpenAI client, Mistral and `*-Turbo` names use Together, and other IDs use Fireworks. Credentials are read from environment variables.
- `biased_consensus/smoothing.py`: shared smoothing for plotted curves and bands.
- `experiments/synthetic/generate.py`: synthetic binary choice and implicit gender-bias debates. Each agent starts with a user prompt; agent answers are then passed as a later user message to the other agents. A `memory` window controls which prior messages accompany the original task. The initial response is the initial opinion. Subsequent model responses are opinion updates. The script does not have a numeric conformity coefficient in the original baseline.
- `experiments/real_world/generate_investment.py` and `_heterogeneous.py`: investment proposal debates, homogeneous or per-agent models/temperatures.
- `experiments/real_world/generate_judge.py` and `_heterogeneous.py`: MT-Bench answer judging, with presentation order swapped across two passes.
- `experiments/theory/simulate.py`: local finite-agent simulations and Fokker–Planck stationary calculations; no LLM requests.
- `analysis/`: trace parsing, outcome coding, parameter fitting, metrics, and plotting. Investment analysis may query Yahoo Finance. Synthetic/gender analysis encodes choices as signed spins, while judge analysis attaches human preference probabilities from MT-Bench.
- `data/`: the two small task datasets, prompt personas, token IDs, and provenance.
- `scripts/`: paper sweeps and a paid-API confirmation guard.

## Original LLM execution flow

1. CLI arguments select task, model(s), agent count, temperature, rounds, bias, and other experimental settings. Temperature, top-p, and logit bias use integer-tenths conventions in the paper commands.
2. Per-agent prompt contexts are initialized with the same task and any configured persona. The first API completion is each agent's private initial response.
3. At each later round, the code collects the prior-round answers from all other agents, optionally subsamples and shuffles them, appends those answers to context, and asks the provider client for an updated answer.
4. The script records `iteration`, `round`, agent index, model, persona, task option, and raw response in a CSV. Existing iteration files are skipped, allowing interrupted sweeps to resume.
5. Analysis scripts load those CSV files, normalize choices, aggregate by round/condition, and fit/plot the paper's observables.

There is no single scalar consensus variable written by the generator. In binary-choice analyses, consensus is typically the absolute mean signed choice, `|mean(spin)|`; the sign retains direction. Judge analysis also measures correctness against human judgments. Gender and synthetic task accuracy are unavailable without a ground-truth label for each agent decision.

## New mechanism integration

`experiments/synthetic/generate.py` retains its original peer-message construction if both mechanism flags are off. With `--adaptive-conformity`, the new evaluator scores peer text, computes `lambda_i = lambda_max * mean(Q_peer)`, then exposes only the highest-scoring `ceil(lambda_i * number_of_peers)` peer responses. The prompt includes the score and instructs independent consideration rather than majority-following. `--minority-protection` computes the prior-round opinion distribution, preserves the original text from minority agents, and adds a reconsideration instruction to the next prompt at the configured frequency. These are prompt-level interventions, not a claim that the provider model obeys them perfectly.

The local default evidence heuristic measures response length, support-language cues, and a small set of lexical contradictions. It is reproducible and replaceable, but is not an external fact-checker. The new mechanism CSV columns retain parser outputs, evidence quality, influence strength, selected peer count, minority labels/shares, and per-agent API errors.

## Baseline, dependencies, and limitations

The original baseline is the synthetic command with both mechanism flags omitted. API generation requires credentials and provider/model availability. The theory path needs the scientific Python stack but no credentials. `analysis/investment.py` additionally depends on network access for market data. Existing output files are Git-ignored. The generator is CLI-oriented and parses arguments at import time; import it as a script rather than as a reusable library.
