"""Verify compatibility, plot convergence and overlays, and summarize Experiment 2 privacy."""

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


def plot_convergence(conv_e1b, conv_e2a, conv_e2b, path):
    """Plot reconstruction convergence separately from classifier validation curves."""
    def aggregate(rows, iter_col, field):
        by_iter = defaultdict(list)
        for row in rows:
            val = row[field]
            if val not in ("", "None", None):
                by_iter[int(row[iter_col])].append(float(val))
        xs = sorted(by_iter)
        med = [float(np.median(by_iter[x])) for x in xs]
        q25 = [float(np.percentile(by_iter[x], 25)) for x in xs]
        q75 = [float(np.percentile(by_iter[x], 75)) for x in xs]
        return np.asarray(xs), np.asarray(med), np.asarray(q25), np.asarray(q75)

    figure, (ax_obj, ax_r) = plt.subplots(1, 2, figsize=(10.0, 3.8), layout="constrained")

    series = (
        ("E1-B · TinyCNN (1/1, N=30)", conv_e1b, "objective", "waveform_pearson_r", "#555555", ":"),
        ("E2-A · TinyCNN (4/1, N=120)", conv_e2a, "objective", "batch_matched_pearson_r", "#1f77b4", "-"),
        ("E2-B · TinyCNN (4/5, N=120)", conv_e2b, "objective", "batch_matched_pearson_r", "#d62728", "-"),
    )

    for label, rows, obj_col, r_col, color, ls in series:
        xs, med, q25, q75 = aggregate(rows, "iteration", obj_col)
        ax_obj.plot(xs, np.maximum(med, 1e-10), label=label, color=color, linestyle=ls, linewidth=1.7)
        ax_obj.fill_between(xs, np.maximum(q25, 1e-10), np.maximum(q75, 1e-10), color=color, alpha=0.12)

        xr, mr, r25, r75 = aggregate(rows, "iteration", r_col)
        ax_r.plot(xr, mr, label=label, color=color, linestyle=ls, linewidth=1.7)
        ax_r.fill_between(xr, r25, r75, color=color, alpha=0.12)

    for ax in (ax_obj, ax_r):
        ax.axvline(600, color="#1f77b4", linestyle="--", linewidth=0.9, alpha=0.5, label="E2 Adam → L-BFGS (600)" if ax is ax_obj else None)
        ax.grid(alpha=0.25)

    ax_obj.set(
        title="Reconstruction convergence: update matching loss",
        xlabel="Optimization iteration (Adam + L-BFGS)",
        ylabel="Objective (log scale, median & IQR)",
        yscale="log",
    )
    ax_obj.legend(frameon=False, fontsize=8)

    ax_r.set(
        title="Reconstruction convergence: matched Pearson r",
        xlabel="Optimization iteration (Adam + L-BFGS)",
        ylabel="Pearson r vs original (median & IQR)",
        ylim=(-0.25, 0.35),
    )
    ax_r.axhline(0.0, color="0.5", linestyle=":", linewidth=0.9)
    ax_r.legend(frameon=False, fontsize=8)
    figure.savefig(path, dpi=180)
    plt.close(figure)


def plot_matched_overlays(bundle_a, bundle_b, scores_a, scores_b, rep_a_id, rep_b_id, path):
    """Plot matched E2-A vs E2-B overlays on the pre-selected median-MSE examples."""
    ids_a = list(bundle_a["sample_ids"])
    ids_b = list(bundle_b["sample_ids"])
    by_id_a = {r["sample_id"]: r for r in scores_a}
    by_id_b = {r["sample_id"]: r for r in scores_b}

    selected = [
        (rep_a_id, "Representative E2-A (nearest median MSE)"),
        (rep_b_id, "Representative E2-B (nearest median MSE)"),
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
        ax_left.plot(time_s, cmp_a, label="E2-A (4/1) recon", color="#1f77b4", linestyle="--", linewidth=1.1)
        ax_left.set_title(
            f"{row_title} · E2-A\n{sample_id} (MSE={float(ra['mse']):.3f}, r={float(ra['pearson_r']):.4f})",
            fontsize=9,
        )
        ax_left.set_ylabel("Normalized MLII (z-score)")
        ax_left.grid(alpha=0.25)
        ax_left.legend(frameon=False, fontsize=8, loc="upper right")

        ax_right = axes[row_idx, 1]
        ax_right.plot(time_s, ref, label="Original ECG", color="black", linewidth=1.2)
        ax_right.plot(time_s, cmp_b, label="E2-B (4/5) recon", color="#d62728", linestyle="--", linewidth=1.1)
        ax_right.set_title(
            f"{row_title} · E2-B\n{sample_id} (MSE={float(rb['mse']):.3f}, r={float(rb['pearson_r']):.4f})",
            fontsize=9,
        )
        ax_right.grid(alpha=0.25)
        ax_right.legend(frameon=False, fontsize=8, loc="upper right")

    axes[1, 0].set_xlabel("Seconds from beat annotation (360 Hz)")
    axes[1, 1].set_xlabel("Seconds from beat annotation (360 Hz)")
    figure.savefig(path, dpi=180)
    plt.close(figure)


def plot_distributions(scores_e1b, matched_e2_rows, path):
    """Plot MSE and Pearson r distributions across E1-B, E2-A, and E2-B."""
    mse_1b = np.asarray([float(r["mse"]) for r in scores_e1b], dtype=np.float64)
    r_1b = np.asarray([float(r["pearson_r"]) for r in scores_e1b], dtype=np.float64)
    mse_2a = np.asarray([r["e2a_mse"] for r in matched_e2_rows], dtype=np.float64)
    r_2a = np.asarray([r["e2a_pearson_r"] for r in matched_e2_rows], dtype=np.float64)
    mse_2b = np.asarray([r["e2b_mse"] for r in matched_e2_rows], dtype=np.float64)
    r_2b = np.asarray([r["e2b_pearson_r"] for r in matched_e2_rows], dtype=np.float64)

    figure, (ax_mse, ax_r) = plt.subplots(1, 2, figsize=(9.8, 3.8), layout="constrained")
    rng = np.random.default_rng(2026)
    labels = ["E1-B (1/1)\nN=30", "E2-A (4/1)\nN=120", "E2-B (4/5)\nN=120"]
    colors = ["#555555", "#1f77b4", "#d62728"]

    ax_mse.boxplot([mse_1b, mse_2a, mse_2b], tick_labels=labels, showfliers=False)
    for x_pos, vals, color in zip((1, 2, 3), (mse_1b, mse_2a, mse_2b), colors):
        jitter = rng.uniform(-0.12, 0.12, size=len(vals))
        ax_mse.scatter(np.full_like(vals, x_pos) + jitter, vals, color=color, alpha=0.45, s=14)
    ax_mse.set(title="Per-window MSE across E2 configurations", ylabel="MSE (z-score²)", yscale="log")
    ax_mse.grid(axis="y", alpha=0.25)

    ax_r.boxplot([r_1b, r_2a, r_2b], tick_labels=labels, showfliers=False)
    for x_pos, vals, color in zip((1, 2, 3), (r_1b, r_2a, r_2b), colors):
        jitter = rng.uniform(-0.12, 0.12, size=len(vals))
        ax_r.scatter(np.full_like(vals, x_pos) + jitter, vals, color=color, alpha=0.45, s=14)
    ax_r.axhline(0.0, color="0.5", linestyle=":", linewidth=1.0)
    ax_r.set(title="Per-window Pearson r across E2 configurations", ylabel="Pearson correlation r", ylim=(-0.4, 0.5))
    ax_r.grid(axis="y", alpha=0.25)

    figure.savefig(path, dpi=180)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--e1b-recon-dir", type=Path, required=True)
    parser.add_argument("--e1b-score-dir", type=Path, required=True)
    parser.add_argument("--e2a-recon-dir", type=Path, required=True)
    parser.add_argument("--e2b-recon-dir", type=Path, required=True)
    parser.add_argument("--e2a-score-dir", type=Path, required=True)
    parser.add_argument("--e2b-score-dir", type=Path, required=True)
    parser.add_argument("--utility-csv", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    if args.output_dir.exists():
        parser.error("Output directory already exists. Choose a new run ID.")

    with np.load(args.e2a_recon_dir / "paired_waveforms.npz", allow_pickle=False) as ba:
        bundle_a = {k: ba[k] for k in ba.files}
    with np.load(args.e2b_recon_dir / "paired_waveforms.npz", allow_pickle=False) as bb:
        bundle_b = {k: bb[k] for k in bb.files}

    if not np.array_equal(bundle_a["sample_ids"], bundle_b["sample_ids"]):
        raise ValueError("Sample ID mismatch between E2-A and E2-B bundles.")
    if not np.array_equal(bundle_a["patient_ids"], bundle_b["patient_ids"]):
        raise ValueError("Patient ID mismatch between E2-A and E2-B bundles.")
    if not np.allclose(bundle_a["reference"], bundle_b["reference"], rtol=0, atol=0):
        raise ValueError("Reference waveform mismatch between E2-A and E2-B bundles.")

    sum_1b = json.loads((args.e1b_recon_dir / "summary.json").read_text(encoding="utf-8"))
    sum_2a = json.loads((args.e2a_recon_dir / "summary.json").read_text(encoding="utf-8"))
    sum_2b = json.loads((args.e2b_recon_dir / "summary.json").read_text(encoding="utf-8"))
    score_1b = json.loads((args.e1b_score_dir / "metrics.json").read_text(encoding="utf-8"))
    score_2a = json.loads((args.e2a_score_dir / "metrics.json").read_text(encoding="utf-8"))
    score_2b = json.loads((args.e2b_score_dir / "metrics.json").read_text(encoding="utf-8"))

    scores_1b_rows = load_csv(args.e1b_score_dir / "metrics.csv")
    scores_2a_rows = load_csv(args.e2a_score_dir / "metrics.csv")
    scores_2b_rows = load_csv(args.e2b_score_dir / "metrics.csv")
    att_2a = {r["sample_id"]: r for r in load_csv(args.e2a_recon_dir / "attempts.csv")}
    att_2b = {r["sample_id"]: r for r in load_csv(args.e2b_recon_dir / "attempts.csv")}
    conv_1b = load_csv(args.e1b_recon_dir / "convergence.csv")
    conv_2a = load_csv(args.e2a_recon_dir / "convergence.csv")
    conv_2b = load_csv(args.e2b_recon_dir / "convergence.csv")
    utility_rows = {r["case"]: r for r in load_csv(args.utility_csv)}

    matched_e2_rows = []
    for ra, rb in zip(scores_2a_rows, scores_2b_rows):
        sid = ra["sample_id"]
        aa = att_2a[sid]
        ab = att_2b[sid]
        matched_e2_rows.append({
            "sample_id": sid,
            "batch_id": aa["batch_id"],
            "round": int(aa["round"]),
            "client_id": aa["client_id"],
            "patient_id": ra["patient_id"],
            "true_label": int(aa["true_label"]),
            "e2a_inferred_label": int(aa["inferred_label"]),
            "e2b_inferred_label": int(ab["inferred_label"]),
            "e2a_assigned_slot": int(aa["assigned_recon_slot"]),
            "e2b_assigned_slot": int(ab["assigned_recon_slot"]),
            "e2a_delta_norm": float(aa["delta_norm"]),
            "e2b_delta_norm": float(ab["delta_norm"]),
            "e2a_final_obj": float(aa["final_objective"]),
            "e2b_final_obj": float(ab["final_objective"]),
            "e2a_mse": float(ra["mse"]),
            "e2a_pearson_r": float(ra["pearson_r"]),
            "e2b_mse": float(rb["mse"]),
            "e2b_pearson_r": float(rb["pearson_r"]),
        })

    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output_dir.parent) as staging:
        out = Path(staging) / "run"
        out.mkdir()
        figs = out / "figures"
        figs.mkdir()

        plot_convergence(conv_1b, conv_2a, conv_2b, figs / "reconstruction-convergence.png")
        plot_matched_overlays(
            bundle_a,
            bundle_b,
            scores_2a_rows,
            scores_2b_rows,
            sum_2a["nearest_median_mse_sample_id"],
            sum_2b["nearest_median_mse_sample_id"],
            figs / "matched-overlays.png",
        )
        plot_distributions(scores_1b_rows, matched_e2_rows, figs / "metric-distributions.png")

        save_csv(out / "matched_e2_pairs.csv", matched_e2_rows)
        save_json(out / "comparison_summary.json", {
            "e2_matched_pairs": len(matched_e2_rows),
            "e2_patients": len({r["patient_id"] for r in matched_e2_rows}),
            "e2_compatibility_verified": True,
            "pairing_method": "Exact minimum-MSE one-to-one bipartite assignment across all 4! = 24 permutations within each 4-window client batch",
            "overlay_selection_rule": "Nearest median MSE per case (pre-committed before viewing figures)",
            "comparability_note": (
                "E2-A and E2-B share the exact 120 reference windows across 30 matched client batches (Rounds 1-3, 24 patients). "
                "E1-B shares the exact starting checkpoint, seed, client schedule, and Rounds 1-3 updates, with 1 window/client (30 windows, 21 patients) "
                "and analytical iDLG label recovery versus batch-4 minimum-MSE bipartite pairing and joint soft-label optimization in E2."
            ),
            "E1-B": {**sum_1b, "scorer_summary": score_1b, "utility": utility_rows.get("E1-B")},
            "E2-A": {**sum_2a, "scorer_summary": score_2a, "utility": utility_rows.get("E2-A")},
            "E2-B": {**sum_2b, "scorer_summary": score_2b, "utility": utility_rows.get("E2-B")},
        })
        out.rename(args.output_dir)

    print(f"Saved Experiment 2 privacy comparison to {args.output_dir}")


if __name__ == "__main__":
    main()
