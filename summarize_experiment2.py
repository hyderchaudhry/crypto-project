"""Verify and summarize the saved Experiment 2 classifier runs."""

import argparse
import csv
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

os.environ.setdefault("MPLCONFIGDIR", str(Path("outputs/.matplotlib").resolve()))

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt


CASES = {"E1-B": (1, 1), "E2-A": (4, 1), "E2-B": (4, 5)}
MATCHED_CONFIG = (
    "seed", "rounds", "participants", "learning_rate", "partitions_sha256", "initial_checkpoint",
    "validation_limit", "evaluate_test", "eval_batch_size",
)


def read_run(path, case):
    config = json.loads((path / "config.json").read_text())
    scores = json.loads((path / "metrics.json").read_text())
    rounds = json.loads((path / "rounds.json").read_text())
    with (path / "metrics.csv").open(newline="") as stream:
        history = list(csv.DictReader(stream))

    batch, steps = CASES[case]
    if (config["case_id"], config["model"], config["mode"], config["batch_size"], config["local_steps"]) != (
        case, "cnn", "full", batch, steps,
    ):
        raise ValueError(f"Unexpected model or case settings in {path}.")
    if not config["evaluate_test"] or config["validation_limit"] is not None:
        raise ValueError(f"Expected full validation and held-out test scores in {path}.")
    participants = config["participants"]
    for number, row in enumerate(rounds, start=1):
        if (
            row["round"] != number or len(row["clients"]) != participants or len(set(row["clients"])) != participants
            or (row["batch_size"], row["local_steps"], row["samples"]) != (batch, steps, batch * participants)
        ):
            raise ValueError(f"Inconsistent client schedule in {path} at round {number}.")
    if len(rounds) != config["rounds"] or [int(row["round"]) for row in history] != list(range(len(rounds) + 1)):
        raise ValueError(f"Incomplete round or metric history in {path}.")
    for metric in ("accuracy", "macro_f1"):
        if float(history[-1][metric]) != scores["validation"][metric]:
            raise ValueError(f"Final validation {metric} disagrees with the history in {path}.")
    return config, scores, rounds, history


def make_figure(histories, rows, destination):
    figure, (validation, heldout) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for row, (case, history) in zip(rows, histories.items()):
        label = f"{case} ({row['batch_size']}/{row['local_steps']})"
        validation.plot([int(r["round"]) for r in history], [float(r["macro_f1"]) for r in history], label=label)
    validation.set(xlabel="Communication round", ylabel="Macro-F1", title="Validation by round", ylim=(0, 1))
    validation.legend(title="Case (batch / steps)", frameon=False, loc="lower right")

    positions = range(len(rows))
    width = 0.34
    for offset, metric, label, color in ((-width / 2, "test_accuracy", "Accuracy", "#357aa2"),
                                         (width / 2, "test_macro_f1", "Macro-F1", "#cc6b32")):
        bars = heldout.bar([p + offset for p in positions], [row[metric] for row in rows], width,
                           label=label, color=color)
        heldout.bar_label(bars, fmt="%.3f", padding=3, fontsize=9)
    heldout.set(title="Held-out test after round 30", ylabel="Score", ylim=(0, 1))
    heldout.set_xticks(list(positions), [row["case"] for row in rows])
    heldout.legend(frameon=False, loc="upper right")
    for axis in (validation, heldout):
        axis.set_axisbelow(True)
        axis.grid(axis="y", alpha=0.25)
    figure.savefig(destination, dpi=180)
    plt.close(figure)


def summarize(paths, output_dir):
    runs = {case: read_run(path, case) for case, path in zip(CASES, paths)}
    baseline, _, baseline_rounds, baseline_history = runs["E1-B"]
    if (baseline["rounds"], baseline["participants"]) != (30, 10):
        raise ValueError("Expected the full 30-round, 10-participant experiment.")

    rows = []
    histories = {}
    for case, (config, scores, rounds, history) in runs.items():
        if any(config[key] != baseline[key] for key in MATCHED_CONFIG):
            raise ValueError(f"Shared training settings differ for {case}.")
        if [row["clients"] for row in rounds] != [row["clients"] for row in baseline_rounds]:
            raise ValueError(f"Client selections differ for {case}.")
        if history[0] != baseline_history[0]:
            raise ValueError(f"Initial validation scores differ for {case}.")
        rows.append({
            "case": case, "batch_size": config["batch_size"], "local_steps": config["local_steps"],
            "validation_accuracy": scores["validation"]["accuracy"],
            "validation_macro_f1": scores["validation"]["macro_f1"],
            "test_accuracy": scores["test"]["accuracy"], "test_macro_f1": scores["test"]["macro_f1"],
            "validation_windows": scores["validation"]["samples"], "test_windows": scores["test"]["samples"],
            "payload_bytes_per_client": scores["payload_bytes"],
        })
        histories[case] = history

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir.parent) as staging:
        output = Path(staging) / "comparison"
        figures = output / "figures"
        figures.mkdir(parents=True)
        with (output / "utility.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        metadata = {"runs": dict(zip(CASES, map(str, paths))), "shared_settings": {
            key: baseline[key] for key in MATCHED_CONFIG
        }, "client_schedule_matched": True}
        (output / "config.json").write_text(json.dumps(metadata, indent=2) + "\n")
        make_figure(histories, rows, figures / "utility-comparison.png")
        output.rename(output_dir)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--e1b", required=True, type=Path)
    parser.add_argument("--e2a", required=True, type=Path)
    parser.add_argument("--e2b", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error("Output directory already exists. Choose a new run ID.")
    summarize((args.e1b, args.e2a, args.e2b), args.output_dir)
    print(f"Saved verified utility comparison to {args.output_dir}")


if __name__ == "__main__":
    main()
