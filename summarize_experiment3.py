"""Summarize saved classifier utility and resource measurements for Experiment 3."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from prepare_setup import EXPECTED_PARAMETERS, EXPERIMENT_CASES, plt, save_csv, save_json


CASES = {"E1-B": "Full CNN", "E3-A": "Adapter + head", "E3-B": "Head only"}
SHARED_FIELDS = (
    "seed", "rounds", "participants", "learning_rate", "partitions_sha256", "initial_checkpoint",
    "validation_limit", "evaluate_test", "eval_batch_size", "torch_threads",
)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def summarize_runs(paths):
    configs = {case: read_json(path / "config.json") for case, path in paths.items()}
    baseline = configs["E1-B"]
    if (baseline["rounds"], baseline["participants"], baseline["validation_limit"], baseline["evaluate_test"]) != (
        30, 10, None, True,
    ) or not baseline["initial_checkpoint"]:
        raise ValueError("Expected the full Experiment 3 protocol and shared CNN checkpoint.")

    baseline_schedule = read_json(paths["E1-B"] / "rounds.json")
    if len(baseline_schedule) != 30 or any(
        row["round"] != index or len(row["clients"]) != 10 or len(set(row["clients"])) != 10
        or (row["batch_size"], row["local_steps"], row["samples"]) != (1, 1, 10)
        for index, row in enumerate(baseline_schedule, start=1)
    ):
        raise ValueError("The baseline round schedule is incomplete or inconsistent.")

    rows = []
    for case, path in paths.items():
        config = configs[case]
        if config["case_id"] != case or any(config[key] != value for key, value in EXPERIMENT_CASES[case].items()):
            raise ValueError(f"Unexpected training settings for {case}.")
        if any(config[key] != baseline[key] for key in SHARED_FIELDS):
            raise ValueError(f"Shared run settings differ for {case}.")
        if read_json(path / "rounds.json") != baseline_schedule:
            raise ValueError(f"Client schedule differs for {case}.")

        metrics = read_json(path / "metrics.json")
        parameters = EXPECTED_PARAMETERS[config["mode"]]
        if (metrics["trainable_parameters"], metrics["payload_bytes"]) != (parameters, 4 * parameters):
            raise ValueError(f"Incorrect parameter counts or FP32 payload size for {case}.")
        memory = metrics["client_memory"]
        if not memory or memory["peak_rss_bytes"] <= 0 or memory["torch_threads"] != baseline["torch_threads"]:
            raise ValueError(f"Missing or mismatched client memory probe for {case}.")
        rows.append({
            "case": case, "mode": configs[case]["mode"], "trainable_parameters": parameters,
            "payload_bytes_per_client": metrics["payload_bytes"], "client_peak_rss_bytes": memory["peak_rss_bytes"],
            "memory_platform": memory["platform"], "memory_threads": memory["torch_threads"],
            "validation_windows": metrics["validation"]["samples"], "test_windows": metrics["test"]["samples"],
            "validation_accuracy": metrics["validation"]["accuracy"], "validation_macro_f1": metrics["validation"]["macro_f1"],
            "test_accuracy": metrics["test"]["accuracy"], "test_macro_f1": metrics["test"]["macro_f1"],
        })
    for key in ("memory_platform", "validation_windows", "test_windows"):
        if len({row[key] for row in rows}) != 1:
            raise ValueError(f"Runs do not share {key}.")
    return rows, {key: baseline[key] for key in SHARED_FIELDS}


def plot_results(rows, path):
    figure, (utility, payload, memory) = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    positions = list(range(len(rows)))
    width = 0.34
    for offset, key, label, color in ((-width / 2, "test_accuracy", "Accuracy", "#357aa2"),
                                      (width / 2, "test_macro_f1", "Macro-F1", "#cc6b32")):
        bars = utility.bar([x + offset for x in positions], [row[key] for row in rows], width, label=label, color=color)
        utility.bar_label(bars, fmt="%.3f", padding=3, fontsize=9)
    utility.set(title="Held-out test at round 30", ylabel="Score", ylim=(0, 1))
    utility.legend(loc="upper right", frameon=False, fontsize=9)

    colors = ("#536575", "#357aa2", "#629247")
    sizes = [row["payload_bytes_per_client"] for row in rows]
    rss = [row["client_peak_rss_bytes"] / 1024**2 for row in rows]
    size_bars = payload.bar(positions, sizes, color=colors, width=0.64)
    payload.bar_label(size_bars, labels=[f"{size:,}" for size in sizes], padding=3, fontsize=9)
    payload.set(title="FP32 update payload", ylabel="Bytes per client", ylim=(0, 1.14 * max(sizes)))
    rss_bars = memory.bar(positions, rss, color=colors, width=0.64)
    memory.bar_label(rss_bars, fmt="%.1f", padding=3, fontsize=9)
    memory.set(title="One-batch client peak RSS", ylabel="MiB", ylim=(0, 1.14 * max(rss)))
    for axis in (utility, payload, memory):
        axis.set_xticks(positions, list(CASES.values()), fontsize=9)
        axis.set_axisbelow(True)
        axis.grid(axis="y", alpha=0.25)
    figure.savefig(path, dpi=180)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--e1b", required=True, type=Path)
    parser.add_argument("--e3a", required=True, type=Path)
    parser.add_argument("--e3b", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error("Output directory already exists. Choose a new run ID.")
    runs = dict(zip(CASES, (args.e1b, args.e3a, args.e3b)))
    rows, shared = summarize_runs(runs)
    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output_dir.parent) as staging:
        output = Path(staging) / "comparison"
        figures = output / "figures"
        figures.mkdir(parents=True)
        save_csv(output / "utility-resource.csv", rows)
        save_json(output / "config.json", {"runs": {key: str(path) for key, path in runs.items()}, "shared_settings": shared})
        plot_results(rows, figures / "utility-resource.png")
        output.rename(args.output_dir)
    print(f"Saved utility and resource comparison to {args.output_dir}")


if __name__ == "__main__":
    main()
