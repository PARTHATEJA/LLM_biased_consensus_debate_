# Experiment guide

## Install and local checks

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e .
python -m unittest discover -s tests -v
python experiments/theory/simulate.py --agents 11 --states 2 --trials 20 --steps 1000 --burn-in 500
```

## Original API baseline

Set only the provider key needed for the model, then use the original command with both mechanism flags absent:

```powershell
$env:OPENAI_API_KEY = "..."
python experiments/synthetic/generate.py --task synthetic --model gpt-4.1-nano-2025-04-14 --rounds 6 --temperature 12 --h 4 --agents 11 --option O --memory 1 --cot 0 --topp 10 --iter 10 --sparse 100 --conf 0 --syc 0 --reason 0
```

## Four configurations

Use the same model, seeds, dataset, and all remaining arguments for all four arms. Each trial makes `agents × rounds` completion calls. For example, 11 agents × 6 rounds × 10 iterations is 660 calls per arm, or 2,640 across four arms. API retries can increase actual requests. The planned one-model pilot therefore costs at least 2,640 completion calls; actual monetary cost depends on provider/model and tokens. The paper sweep has 11 models, 8 temperatures, 25 bias values, 2 tasks, 10 iterations, 11 agents, and 6 rounds: 660,000 nominal completion calls.

```powershell
$common = @('--task','synthetic','--model','gpt-4.1-nano-2025-04-14','--rounds','6','--temperature','12','--h','4','--agents','11','--option','O','--memory','1','--cot','0','--topp','10','--iter','10','--sparse','100','--conf','0','--syc','0','--reason','0','--seed','2026')
python experiments/synthetic/generate.py @common
python experiments/synthetic/generate.py @common --adaptive-conformity
python experiments/synthetic/generate.py @common --minority-protection
python experiments/synthetic/generate.py @common --adaptive-conformity --minority-protection
```

The two local mechanisms do not add LLM calls, but they modify prompts. Set the provider API key before running an API arm. Model pricing should be checked with the provider at execution time; this project cannot estimate dollar cost from prompt-call counts alone.

## API-free mechanism checks

```powershell
python -m unittest discover -s tests -v
```

These tests check the evaluator, quality-dependent exposure, opinion parsing, distribution-based minority detection, advocacy text, and all four configurations with a mocked provider. They do not claim an LLM outcome benefit.

## Results

API traces are written under `outputs/` by default. Each enabled run filename contains mechanism settings. Summarize actual trace CSVs and create consensus, diversity, and minority-survival plots with:

```powershell
python analysis/mechanisms.py --input-dir outputs --output-dir results
```

This writes run-level CSVs, configuration summaries, and PNGs under `results/`. Decision accuracy is not plotted for synthetic/gender tasks because these data do not provide per-decision ground truth. Do not treat a synthetic unit fixture or heuristic quality score as decision accuracy or evidence of improved consensus.
