"""Verify compatibility, plot convergence and overlays, and summarize Experiment 1."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from prepare_setup import plt, save_csv, save_json


def load_csv(path):
    with path.open("r", newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def plot_convergence(conv_a, conv_b, path):
    """Plot reconstruction optimization convergence separately from classifier validation."""
    def aggregate(rows, field):
        by_iter = defaultdict(list)
        for row in rows:
            val = row[field]
            if val not in ("", "None", None):
                by_iter[int(row["iteration"])].append(float(val))
        xs = sorted(by_iter)
        med = [float(np.median(by_iter[x])) for x in xs]
        q25 = [float(np.percentile(by_iter[x], 25)) for x in xs]
        q75 = [float(np.percentile(by_iter[x], 75)) for x in xs]
        return np.asarray(xs), np.asarray(med), np.asarray(q25), np.asarray(q75)

    figure, (ax_obj, ax_r) = plt.subplots(1, 2, figsize=(9.5, 3.6), layout="constrained")

    for label, rows, color in (
        ("E1-A · MLP", conv_a, "#1f77b4"),
        ("E1-B · TinyCNN", conv_b, "#d62728"),
    ):
        xs, med, q25, q75 = aggregate(rows, "objective")
        # Clamp tiny negative float artifacts around zero for log display.
        med_pos = np.maximum(med, 1e-10)
        q25_pos = np.maximum(q25, 1e-10)
        q75_pos = np.maximum(q75, 1e-10)
        ax_obj.plot(xs, med_pos, label=label, color=color, linewidth=1.8)
        ax_obj.fill_between(xs, q25_pos, q75_pos, color=color, alpha=0.18)

        xr, mr, r25, r75 = aggregate(rows, "waveform_pearson_r")
        ax_r.plot(xr, mr, label=label, color=color, linewidth=1.8)
        ax_r.fill_between(xr, r25, r75, color=color, alpha=0.18)

    for ax in (ax_obj, ax_r):
        ax.axvline(800, color="0.45", linestyle=":", linewidth=1.0, label="Adam → L-BFGS" if ax is ax_obj else None)
        ax.grid(alpha=0.25)

    ax_obj.set(
        title="Reconstruction convergence: gradient matching loss",
        xlabel="Optimization iteration (0–799 Adam, 850–1050 L-BFGS)",
        ylabel="Objective (log scale, median & IQR)",
        yscale="log",
    )
    ax_obj.legend(frameon=False, fontsize=8.5)

    ax_r.set(
        title="Reconstruction convergence: waveform Pearson r",
        xlabel="Optimization iteration (0–799 Adam, 850–1050 L-BFGS)",
        ylabel="Pearson r vs original (median & IQR)",
        ylim=(-0.35, 1.08),
    )
    ax_r.legend(frameon=False, fontsize=8.5)
    figure.savefig(path, dpi=180)
    plt.close(figure)


def plot_matched_overlays(bundle_a, bundle_b, scores_a, scores_b, rep_a_id, rep_b_id, path):
    """Plot matched E1-A vs E1-B overlays on the pre-selected median-MSE examples."""
    ids_a = list(bundle_a["sample_ids"])
    ids_b = list(bundle_b["sample_ids"])
    by_id_a = {r["sample_id"]: r for r in scores_a}
    by_id_b = {r["sample_id"]: r for r in scores_b}

    selected = [
        (rep_a_id, "Representative E1-A (nearest median MSE)"),
        (rep_b_id, "Representative E1-B (nearest median MSE)"),
    ]

    figure, axes = plt.subplots(2, 2, figsize=(10.5, 5.4), layout="constrained", sharex=True, sharey="row")
    time_s = (np.arange(512) - 256) / 360.0

    for row_idx, (sample_id, row_title) in enumerate(selected):
        idx_a = ids_a.index(sample_id)
        idx_b = ids_b.index(sample_id)
        ref = bundle_a["reference"][idx_a]
        cmp_a = bundle_a["comparison"][idx_a]
        cmp_b = bundle_b["comparison"][idx_b]
        ra, rb = by_id_a[sample_id], by_id_b[sample_id]

        ax_left = axes[row_idx, 0]
        ax_left.plot(time_s, ref, label="Original ECG", color="black", linewidth=1.2)
        ax_left.plot(time_s, cmp_a, label="E1-A (MLP) recon", color="#1f77b4", linestyle="--", linewidth=1.1)
        ax_left.set_title(
            f"{row_title} · E1-A\n{sample_id} (MSE={float(ra['mse']):.2e}, r={float(ra['pearson_r']):.4f})",
            fontsize=9,
        )
        ax_left.set_ylabel("Normalized MLII (z-score)")
        ax_left.grid(alpha=0.25)
        ax_left.legend(frameon=False, fontsize=8, loc="upper right")

        ax_right = axes[row_idx, 1]
        ax_right.plot(time_s, ref, label="Original ECG", color="black", linewidth=1.2)
        ax_right.plot(time_s, cmp_b, label="E1-B (CNN) recon", color="#d62728", linestyle="--", linewidth=1.1)
        ax_right.set_title(
            f"{row_title} · E1-B\n{sample_id} (MSE={float(rb['mse']):.3f}, r={float(rb['pearson_r']):.4f})",
            fontsize=9,
        )
        ax_right.grid(alpha=0.25)
        ax_right.legend(frameon=False, fontsize=8, loc="upper right")

    axes[1, 0].set_xlabel("Seconds from beat annotation (360 Hz)")
    axes[1, 1].set_xlabel("Seconds from beat annotation (360 Hz)")
    figure.savefig(path, dpi=180)
    plt.close(figure)


def plot_distributions(matched_rows, path):
    """Plot MSE and Pearson r distributions across the 30 matched samples."""
    mse_a = np.asarray([r["e1a_mse"] for r in matched_rows], dtype=np.float64)
    mse_b = np.asarray([r["e1b_mse"] for r in matched_rows], dtype=np.float64)
    r_a = np.asarray([r["e1a_pearson_r"] for r in matched_rows], dtype=np.float64)
    r_b = np.asarray([r["e1b_pearson_r"] for r in matched_rows], dtype=np.float64)

    figure, (ax_mse, ax_r) = plt.subplots(1, 2, figsize=(8.8, 3.6), layout="constrained")
    rng = np.random.default_rng(2026)

    ax_mse.boxplot([np.maximum(mse_a, 1e-12), mse_b], tick_labels=["E1-A · MLP", "E1-B · TinyCNN"], showfliers=False)
    for x_pos, vals, color in ((1, np.maximum(mse_a, 1e-12), "#1f77b4"), (2, mse_b, "#d62728")):
        jitter = rng.uniform(-0.1, 0.1, size=len(vals))
        ax_mse.scatter(np.full_like(vals, x_pos) + jitter, vals, color=color, alpha=0.65, s=18)
    ax_mse.set(title="Per-window MSE (30 matched samples)", ylabel="MSE (z-score², log scale)", yscale="log")
    ax_mse.grid(axis="y", alpha=0.25)

    ax_r.boxplot([r_a, r_b], tick_labels=["E1-A · MLP", "E1-B · TinyCNN"], showfliers=False)
    for x_pos, vals, color in ((1, r_a, "#1f77b4"), (2, r_b, "#d62728")):
        jitter = rng.uniform(-0.1, 0.1, size=len(vals))
        ax_r.scatter(np.full_like(vals, x_pos) + jitter, vals, color=color, alpha=0.65, s=18)
    ax_r.axhline(0.0, color="0.5", linestyle=":", linewidth=1.0)
    ax_r.set(title="Per-window Pearson r (30 matched samples)", ylabel="Pearson correlation r", ylim=(-0.4, 1.08))
    ax_r.grid(axis="y", alpha=0.25)

    figure.savefig(path, dpi=180)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--e1a-recon-dir", type=Path, required=True)
    parser.add_argument("--e1b-recon-dir", type=Path, required=True)
    parser.add_argument("--e1a-score-dir", type=Path, required=True)
    parser.add_argument("--e1b-score-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    if args.output_dir.exists():
        parser.error("Output directory already exists. Choose a new run ID.")

    with np.load(args.e1a_recon_dir / "paired_waveforms.npz", allow_pickle=False) as ba:
        bundle_a = {k: ba[k] for k in ba.files}
    with np.load(args.e1b_recon_dir / "paired_waveforms.npz", allow_pickle=False) as bb:
        bundle_b = {k: bb[k] for k in bb.files}

    # Compatibility checks: identical sample IDs, patient IDs, and reference arrays.
    if not np.array_equal(bundle_a["sample_ids"], bundle_b["sample_ids"]):
        raise ValueError("Sample ID mismatch between E1-A and E1-B bundles.")
    if not np.array_equal(bundle_a["patient_ids"], bundle_b["patient_ids"]):
        raise ValueError("Patient ID mismatch between E1-A and E1-B bundles.")
    if not np.allclose(bundle_a["reference"], bundle_b["reference"], rtol=0, atol=0):
        raise ValueError("Reference waveform mismatch between E1-A and E1-B bundles.")

    sum_a = json.loads((args.e1a_recon_dir / "summary.json").read_text(encoding="utf-8"))
    sum_b = json.loads((args.e1b_recon_dir / "summary.json").read_text(encoding="utf-8"))
    score_sum_a = json.loads((args.e1a_score_dir / "metrics.json").read_text(encoding="utf-8"))
    score_sum_b = json.loads((args.e1b_score_dir / "metrics.json").read_text(encoding="utf-8"))

    scores_a = load_csv(args.e1a_score_dir / "metrics.csv")
    scores_b = load_csv(args.e1b_score_dir / "metrics.csv")
    attempts_a = {r["sample_id"]: r for r in load_csv(args.e1a_recon_dir / "attempts.csv")}
    attempts_b = {r["sample_id"]: r for r in load_csv(args.e1b_recon_dir / "attempts.csv")}
    conv_a = load_csv(args.e1a_recon_dir / "convergence.csv")
    conv_b = load_csv(args.e1b_recon_dir / "convergence.csv")

    matched_rows = []
    for ra, rb in zip(scores_a, scores_b):
        sid = ra["sample_id"]
        att_a = attempts_a[sid]
        att_b = attempts_b[sid]
        matched_rows.append({
            "sample_id": sid,
            "round": int(att_a["round"]),
            "client_id": att_a["client_id"],
            "patient_id": ra["patient_id"],
            "true_label": int(att_a["true_label"]),
            "e1a_inferred_label": int(att_a["inferred_label"]),
            "e1b_inferred_label": int(att_b["inferred_label"]),
            "e1a_grad_norm": float(att_a["grad_norm"]),
            "e1b_grad_norm": float(att_b["grad_norm"]),
            "e1a_final_obj": float(att_a["final_objective"]),
            "e1b_final_obj": float(att_b["final_objective"]),
            "e1a_mse": float(ra["mse"]),
            "e1a_pearson_r": float(ra["pearson_r"]),
            "e1b_mse": float(rb["mse"]),
            "e1b_pearson_r": float(rb["pearson_r"]),
        })

    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output_dir.parent) as staging:
        out = Path(staging) / "run"
        out.mkdir()
        figs = out / "figures"
        figs.mkdir()

        plot_convergence(conv_a, conv_b, figs / "reconstruction-convergence.png")
        plot_matched_overlays(
            bundle_a,
            bundle_b,
            scores_a,
            scores_b,
            sum_a["nearest_median_mse_sample_id"],
            sum_b["nearest_median_mse_sample_id"],
            figs / "matched-overlays.png",
        )
        plot_distributions(matched_rows, figs / "metric-distributions.png")

        save_csv(out / "matched_pairs.csv", matched_rows)
        save_json(out / "comparison_summary.json", {
            "matched_pairs": len(matched_rows),
            "patients": len({r["patient_id"] for r in matched_rows}),
            "compatibility_verified": True,
            "overlay_selection_rule": "Nearest median MSE per case (pre-committed before viewing figures)",
            "E1-A": {**sum_a, "scorer_summary": score_sum_a},
            "E1-B": {**sum_b, "scorer_summary": score_sum_b},
        })
        out.rename(args.output_dir)

    print(f"Saved Experiment 1 comparison summary to {args.output_dir}")


if __name__ == "__main__":
    main()
