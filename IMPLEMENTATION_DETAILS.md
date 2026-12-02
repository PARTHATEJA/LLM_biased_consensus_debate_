# Implementation details

## Adaptive conformity

For agent `i` at round `t`, each received peer response `j` gets a heuristic quality `Q_ij` in `[0,1]`. Components are:

- relevance proxy: `min(1, word_count / 12)`;
- factual-support proxy: `min(1, support_cue_count / 2)`;
- logical-consistency proxy: 1 unless a configured lexical contradiction pair is present, otherwise 0.

`Q_ij` is the unweighted mean of these components. The received quality is `Q_i(t) = mean_j Q_ij`, or zero if no peer answer exists. The influence budget is `lambda_i(t) = lambda_max * Q_i(t)` with `lambda_max` in `[0,1]`. The implementation exposes the top `ceil(lambda_i(t) * n_peers)` responses by quality (stable tie order); this changes the peer text in the next prompt. The per-agent CSV records `Q_i(t)`, `lambda_i(t)`, and selected peer count.

This is an operational testable influence intervention; it does not multiply generated text. The evidence evaluator is a protocol with a default heuristic implementation. Its scores are structural proxies and cannot establish factual correctness. Replace or compare evaluators before interpreting them as truth assessments.

## Minority opinion preservation

For a prior-round distribution over parsed options `c`, the share is `p_t(c) = n_t(c) / n_valid,t`. An option is designated minority when `p_t(c) < threshold` (default 0.4). The next prompt includes the original response text from agents holding those options, explicitly framed for evaluation and without prescribing acceptance. `--advocacy-frequency k` inserts this stage every `k` rounds. The generator records minority option labels, option share, and whether advocacy text appeared. Survival and adoption are derived from consecutive round distributions; these require at least two valid-choice rounds.

## Configuration

The original path remains the default. The two switches are independent:

- `--adaptive-conformity` enables evidence scoring and quality-ranked peer exposure.
- `--minority-protection` enables prior-round minority detection and advocacy.
- `--max-influence` sets `lambda_max` (default 0.7).
- `--minority-threshold` sets the strict share threshold (default 0.4).
- `--advocacy-frequency` sets the round interval (default 1).
- `--evidence-evaluator heuristic` selects the current evaluator.
- `--seed` (default omitted) offsets the original deterministic iteration/agent seed scheme and is passed to chat-completion endpoints that support it. The Responses API path does not receive it. Omitting it retains the baseline API request; set a seed explicitly for matched reproducibility runs.

Provider errors are retained as per-agent `error` values while other completions continue. An iteration-level failure writes a neighboring `.error.txt` file and does not stop other iteration tasks. Partial failed iterations are not silently treated as successful API outcomes.

## Outcome metrics for the four-arm study

- Binary consensus: `|m_t|`, where each valid option is mapped to `+1/-1`, and `m_t` is the population mean.
- Consensus rate: fraction of trials with `|m_t| = 1` at a specified round; use a tolerance for larger option sets.
- Consensus time: first round with a unanimous valid-choice population; censored if no consensus occurs.
- Diversity: Shannon entropy `-sum_c p_t(c) log(p_t(c))`, reported with option count and missing-choice count.
- Minority survival: fraction of minority labels at `t` also present among valid choices at `t+1`.
- Minority adoption: fraction of prior minority labels whose share increases at `t+1`; report the baseline minority size and exclude absent minorities.
- Accuracy: unavailable for the synthetic binary-choice and implicit-bias tasks as currently encoded. Judge accuracy can use the human judgments already provided by MT-Bench.
- Bias amplification: requires an explicitly defined bias direction and ground truth. On synthetic tasks, report signed choice drift relative to the seeded/local bias condition; this is not equivalent to accuracy.
- Evidence quality: mean heuristic `Q_i(t)` among usable peer responses; descriptive only.
- Cost: API calls are agents × rounds × iterations per condition; monetary cost depends on provider token usage and current prices, which are not available from current traces.

`python analysis/mechanisms.py --input-dir outputs --output-dir results` produces per-run round metrics, configuration summary CSV, consensus-time summary, minority transition CSV, and plots for unanimity, diversity, and minority survival. It intentionally does not generate an accuracy plot for the synthetic task.

Mechanism-enabled files receive configuration tags to avoid collisions with baseline outputs. Existing original analysis scripts expect original filename patterns; use the mechanism-specific summary workflow or adapt its input glob when analyzing tagged traces.
