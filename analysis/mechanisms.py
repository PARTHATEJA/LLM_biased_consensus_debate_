"""Summarize mechanism-tagged synthetic debate CSV traces."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _condition(frame):
    adaptive = bool(frame["adaptive_conformity"].fillna(False).astype(bool).any())
    minority = bool(frame["minority_protection"].fillna(False).astype(bool).any())
    return {
        (False, False): "Baseline",
        (True, False): "Adaptive conformity",
        (False, True): "Minority protection",
        (True, True): "Combined",
    }[(adaptive, minority)]


def summarize_files(files):
    run_rounds = []
    minority_transitions = []
    for filename in files:
        frame = pd.read_csv(filename)
        if not {"round", "parsed_choice", "adaptive_conformity", "minority_protection"}.issubset(frame.columns):
            continue
        frame["parsed_choice"] = frame["parsed_choice"].replace("", np.nan)
        condition = _condition(frame)
        for round_index, group in frame.groupby("round"):
            choices = group["parsed_choice"].dropna()
            shares = choices.value_counts(normalize=True).to_dict()
            run_rounds.append({
                "run": Path(filename).stem,
                "condition": condition,
                "round": int(round_index),
                "n_agents": len(group),
                "n_valid": len(choices),
                "consensus": float(choices.nunique() == 1) if len(choices) else np.nan,
                "consensus_strength": max(shares.values()) if shares else np.nan,
                "diversity": float(-sum(p * np.log(p) for p in shares.values())) if shares else np.nan,
                "mean_evidence_quality": pd.to_numeric(group.get("evidence_quality"), errors="coerce").mean()
                if "evidence_quality" in group else np.nan,
                "minority_choices": json.loads(group["minority_choices"].dropna().iloc[0])
                if "minority_choices" in group and len(group["minority_choices"].dropna()) else [],
                "shares": shares,
            })

    runs = pd.DataFrame(run_rounds)
    if runs.empty:
        raise ValueError("No synthetic mechanism CSVs with parsed_choice metadata were found.")

    for _, run in runs.groupby("run", sort=False):
        run = run.sort_values("round")
        for previous, current in zip(run.to_dict("records"), run.iloc[1:].to_dict("records")):
            minority = previous["minority_choices"]
            if not minority:
                continue
            next_shares = current["shares"]
            survived = [choice for choice in minority if choice in next_shares]
            gained = [choice for choice in minority if next_shares.get(choice, 0) > previous["shares"].get(choice, 0)]
            minority_transitions.append({
                "run": previous["run"], "condition": previous["condition"],
                "round": current["round"], "minority_survival_rate": len(survived) / len(minority),
                "minority_gain_rate": len(gained) / len(minority),
            })

    transitions = pd.DataFrame(minority_transitions)
    summary = runs.groupby(["condition", "round"], as_index=False).agg(
        trials=("run", "nunique"),
        consensus_rate=("consensus", "mean"),
        mean_consensus_strength=("consensus_strength", "mean"),
        mean_diversity=("diversity", "mean"),
        mean_evidence_quality=("mean_evidence_quality", "mean"),
    )
    if not transitions.empty:
        transition_summary = transitions.groupby(["condition", "round"], as_index=False).agg(
            minority_survival_rate=("minority_survival_rate", "mean"),
            minority_gain_rate=("minority_gain_rate", "mean"),
        )
        summary = summary.merge(transition_summary, on=["condition", "round"], how="left")
    else:
        summary["minority_survival_rate"] = np.nan
        summary["minority_gain_rate"] = np.nan

    final_round = runs["round"].max()
    final = runs[runs["round"] == final_round]
    consensus_time = []
    for _, run in runs.groupby("run", sort=False):
        unanimous = run.loc[run["consensus"] == 1, "round"]
        consensus_time.append({"run": run["run"].iloc[0], "condition": run["condition"].iloc[0],
                               "consensus_round": float(unanimous.min()) if len(unanimous) else np.nan})
    time_summary = pd.DataFrame(consensus_time).groupby("condition").agg(
        consensus_time_mean=("consensus_round", "mean"),
        consensus_time_observed=("consensus_round", "count"),
        trials=("run", "nunique"),
    ).reset_index()
    return summary, time_summary, runs, transitions


def plot_metric(summary, metric, ylabel, output):
    fig, ax = plt.subplots(figsize=(6, 4))
    for condition, frame in summary.groupby("condition"):
        ax.plot(frame["round"], frame[metric], marker="o", label=condition)
    ax.set(xlabel="Discussion round", ylabel=ylabel)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    files = sorted(args.input_dir.glob("*.csv"))
    summary, consensus_time, runs, transitions = summarize_files(files)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.output_dir / "mechanism_summary.csv", index=False)
    consensus_time.to_csv(args.output_dir / "consensus_time.csv", index=False)
    runs.drop(columns=["minority_choices", "shares"]).to_csv(args.output_dir / "run_round_metrics.csv", index=False)
    transitions.to_csv(args.output_dir / "minority_transitions.csv", index=False)
    plot_metric(summary, "consensus_rate", "Unanimous trial fraction", args.output_dir / "consensus_by_round.png")
    plot_metric(summary, "mean_diversity", "Mean choice entropy (nats)", args.output_dir / "diversity_by_round.png")
    plot_metric(summary, "minority_survival_rate", "Minority label survival fraction", args.output_dir / "minority_survival.png")
    print(f"Wrote summaries and plots to {args.output_dir}")


if __name__ == "__main__":
    main()
