"""Verify compatibility, plot convergence and overlays, and summarize Experiment 3 privacy."""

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


def plot_convergence(conv_1b, conv_3a, conv_3b, path):
    """Plot reconstruction convergence separately from classifier validation curves."""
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

    figure, (ax_obj, ax_r) = plt.subplots(1, 2, figsize=(10.0, 3.8), layout="constrained")

    series = (
        ("E1-B · Full CNN (2,354 params)", conv_1b, "#536575"),
        ("E3-A · Adapter + head (618 params)", conv_3a, "#357aa2"),
        ("E3-B · Head only (66 params)", conv_3b, "#629247"),
    )

    for label, rows, color in series:
        xs, med, q25, q75 = aggregate(rows, "objective")
        ax_obj.plot(xs, np.maximum(med, 1e-10), label=label, color=color, linewidth=1.7)
        ax_obj.fill_between(xs, np.maximum(q25, 1e-10), np.maximum(q75, 1e-10), color=color, alpha=0.14)

        xr, mr, r25, r75 = aggregate(rows, "waveform_pearson_r")
        ax_r.plot(xr, mr, label=label, color=color, linewidth=1.7)
        ax_r.fill_between(xr, r25, r75, color=color, alpha=0.14)

    for ax in (ax_obj, ax_r):
        ax.axvline(800, color="0.45", linestyle=":", linewidth=1.0, label="Adam → L-BFGS (800)" if ax is ax_obj else None)
        ax.grid(alpha=0.25)

    ax_obj.set(
        title="Reconstruction convergence: gradient matching loss",
        xlabel="Optimization iteration (0–799 Adam, 850–1050 L-BFGS)",
        ylabel="Objective (log scale, median & IQR)",
        yscale="log",
    )
    ax_obj.legend(frameon=False, fontsize=8)

    ax_r.set(
        title="Reconstruction convergence: waveform Pearson r",
        xlabel="Optimization iteration (0–799 Adam, 850–1050 L-BFGS)",
        ylabel="Pearson r vs original (median & IQR)",
        ylim=(-0.25, 0.30),
    )
    ax_r.axhline(0.0, color="0.5", linestyle=":", linewidth=0.9)
    ax_r.legend(frameon=False, fontsize=8)
    figure.savefig(path, dpi=180)
    plt.close(figure)


def plot_matched_overlays(bundle_1b, bundle_3a, bundle_3b, s_1b, s_3a, s_3b, rep_1b, rep_3a, rep_3b, path):
    """Plot matched 3-way overlays on the pre-selected nearest-median-MSE samples."""
    ids = list(bundle_1b["sample_ids"])
    by_1b = {r["sample_id"]: r for r in s_1b}
    by_3a = {r["sample_id"]: r for r in s_3a}
    by_3b = {r["sample_id"]: r for r in s_3b}

    selected = [
        (rep_1b, "E1-B median-MSE"),
        (rep_3a, "E3-A median-MSE"),
        (rep_3b, "E3-B median-MSE"),
    ]

    figure, axes = plt.subplots(3, 3, figsize=(13.5, 7.6), layout="constrained", sharex=True, sharey="row")
    time_s = (np.arange(512) - 256) / 360.0

    cols = (
        ("E1-B · Full CNN", bundle_1b, by_1b, "#536575"),
        ("E3-A · Adapter + head", bundle_3a, by_3a, "#357aa2"),
        ("E3-B · Head only", bundle_3b, by_3b, "#629247"),
    )

    for row_idx, (sample_id, row_label) in enumerate(selected):
        idx = ids.index(sample_id)
        ref = bundle_1b["reference"][idx]
        for col_idx, (case_label, bundle, scores_map, color) in enumerate(cols):
            ax = axes[row_idx, col_idx]
            cmp_w = bundle["comparison"][idx]
            sc = scores_map[sample_id]
            ax.plot(time_s, ref, label="Original ECG", color="black", linewidth=1.1)
            ax.plot(time_s, cmp_w, label=case_label, color=color, linestyle="--", linewidth=1.05)
            ax.set_title(
                f"{case_label} · {sample_id}\nMSE={float(sc['mse']):.3f}, r={float(sc['pearson_r']):.4f}",
                fontsize=8.5,
            )
            if col_idx == 0:
                ax.set_ylabel(f"{row_label}\nNormalized MLII (z-score)", fontsize=8.5)
            if row_idx == 2:
                ax.set_xlabel("Seconds from beat annotation (360 Hz)", fontsize=8.5)
            ax.grid(alpha=0.25)
            ax.legend(frameon=False, fontsize=7.5, loc="upper right")

    figure.savefig(path, dpi=180)
    plt.close(figure)


def plot_distributions(matched_rows, path):
    """Plot MSE and Pearson r distributions across E1-B, E3-A, and E3-B."""
    mse_1b = np.asarray([r["e1b_mse"] for r in matched_rows], dtype=np.float64)
    mse_3a = np.asarray([r["e3a_mse"] for r in matched_rows], dtype=np.float64)
    mse_3b = np.asarray([r["e3b_mse"] for r in matched_rows], dtype=np.float64)
    r_1b = np.asarray([r["e1b_pearson_r"] for r in matched_rows], dtype=np.float64)
    r_3a = np.asarray([r["e3a_pearson_r"] for r in matched_rows], dtype=np.float64)
    r_3b = np.asarray([r["e3b_pearson_r"] for r in matched_rows], dtype=np.float64)

    figure, (ax_mse, ax_r) = plt.subplots(1, 2, figsize=(9.8, 3.8), layout="constrained")
    rng = np.random.default_rng(2026)
    labels = ["E1-B · Full\n(9,416 B)", "E3-A · Adapter+Head\n(2,472 B)", "E3-B · Head only\n(264 B)"]
    colors = ["#536575", "#357aa2", "#629247"]

    ax_mse.boxplot([mse_1b, mse_3a, mse_3b], tick_labels=labels, showfliers=False)
    for x_pos, vals, color in zip((1, 2, 3), (mse_1b, mse_3a, mse_3b), colors):
        jitter = rng.uniform(-0.11, 0.11, size=len(vals))
        ax_mse.scatter(np.full_like(vals, x_pos) + jitter, vals, color=color, alpha=0.65, s=18)
    ax_mse.set(title="Per-window MSE (30 matched windows)", ylabel="MSE (z-score²)", yscale="log")
    ax_mse.grid(axis="y", alpha=0.25)

    ax_r.boxplot([r_1b, r_3a, r_3b], tick_labels=labels, showfliers=False)
    for x_pos, vals, color in zip((1, 2, 3), (r_1b, r_3a, r_3b), colors):
        jitter = rng.uniform(-0.11, 0.11, size=len(vals))
        ax_r.scatter(np.full_like(vals, x_pos) + jitter, vals, color=color, alpha=0.65, s=18)
    ax_r.axhline(0.0, color="0.5", linestyle=":", linewidth=1.0)
    ax_r.set(title="Per-window Pearson r (30 matched windows)", ylabel="Pearson correlation r", ylim=(-0.35, 0.40))
    ax_r.grid(axis="y", alpha=0.25)

    figure.savefig(path, dpi=180)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--e1b-recon-dir", type=Path, required=True)
    parser.add_argument("--e1b-score-dir", type=Path, required=True)
    parser.add_argument("--e3a-recon-dir", type=Path, required=True)
    parser.add_argument("--e3b-recon-dir", type=Path, required=True)
    parser.add_argument("--e3a-score-dir", type=Path, required=True)
    parser.add_argument("--e3b-score-dir", type=Path, required=True)
    parser.add_argument("--utility-resource-csv", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    if args.output_dir.exists():
        parser.error("Output directory already exists. Choose a new run ID.")

    with np.load(args.e1b_recon_dir / "paired_waveforms.npz", allow_pickle=False) as b1:
        bundle_1b = {k: b1[k] for k in b1.files}
    with np.load(args.e3a_recon_dir / "paired_waveforms.npz", allow_pickle=False) as b2:
        bundle_3a = {k: b2[k] for k in b2.files}
    with np.load(args.e3b_recon_dir / "paired_waveforms.npz", allow_pickle=False) as b3:
        bundle_3b = {k: b3[k] for k in b3.files}

    for name, other in (("E3-A", bundle_3a), ("E3-B", bundle_3b)):
        if not np.array_equal(bundle_1b["sample_ids"], other["sample_ids"]):
            raise ValueError(f"Sample ID mismatch between E1-B and {name}.")
        if not np.array_equal(bundle_1b["patient_ids"], other["patient_ids"]):
            raise ValueError(f"Patient ID mismatch between E1-B and {name}.")
        if not np.allclose(bundle_1b["reference"], other["reference"], rtol=0, atol=0):
            raise ValueError(f"Reference waveform mismatch between E1-B and {name}.")

    sum_1b = json.loads((args.e1b_recon_dir / "summary.json").read_text(encoding="utf-8"))
    sum_3a = json.loads((args.e3a_recon_dir / "summary.json").read_text(encoding="utf-8"))
    sum_3b = json.loads((args.e3b_recon_dir / "summary.json").read_text(encoding="utf-8"))
    score_1b = json.loads((args.e1b_score_dir / "metrics.json").read_text(encoding="utf-8"))
    score_3a = json.loads((args.e3a_score_dir / "metrics.json").read_text(encoding="utf-8"))
    score_3b = json.loads((args.e3b_score_dir / "metrics.json").read_text(encoding="utf-8"))

    s_1b_rows = load_csv(args.e1b_score_dir / "metrics.csv")
    s_3a_rows = load_csv(args.e3a_score_dir / "metrics.csv")
    s_3b_rows = load_csv(args.e3b_score_dir / "metrics.csv")
    att_1b = {r["sample_id"]: r for r in load_csv(args.e1b_recon_dir / "attempts.csv")}
    att_3a = {r["sample_id"]: r for r in load_csv(args.e3a_recon_dir / "attempts.csv")}
    att_3b = {r["sample_id"]: r for r in load_csv(args.e3b_recon_dir / "attempts.csv")}
    conv_1b = load_csv(args.e1b_recon_dir / "convergence.csv")
    conv_3a = load_csv(args.e3a_recon_dir / "convergence.csv")
    conv_3b = load_csv(args.e3b_recon_dir / "convergence.csv")
    ur_rows = {r["case"]: r for r in load_csv(args.utility_resource_csv)}

    matched_rows = []
    for r1, r2, r3 in zip(s_1b_rows, s_3a_rows, s_3b_rows):
        sid = r1["sample_id"]
        a1, a2, a3 = att_1b[sid], att_3a[sid], att_3b[sid]
        matched_rows.append({
            "sample_id": sid,
            "round": int(a1["round"]),
            "client_id": a1["client_id"],
            "patient_id": r1["patient_id"],
            "true_label": int(a1["true_label"]),
            "e1b_inferred_label": int(a1["inferred_label"]),
            "e3a_inferred_label": int(a2["inferred_label"]),
            "e3b_inferred_label": int(a3["inferred_label"]),
            "e1b_grad_norm": float(a1["grad_norm"]),
            "e3a_grad_norm": float(a2["grad_norm"]),
            "e3b_grad_norm": float(a3["grad_norm"]),
            "e1b_final_obj": float(a1["final_objective"]),
            "e3a_final_obj": float(a2["final_objective"]),
            "e3b_final_obj": float(a3["final_objective"]),
            "e1b_mse": float(r1["mse"]),
            "e1b_pearson_r": float(r1["pearson_r"]),
            "e3a_mse": float(r2["mse"]),
            "e3a_pearson_r": float(r2["pearson_r"]),
            "e3b_mse": float(r3["mse"]),
            "e3b_pearson_r": float(r3["pearson_r"]),
        })

    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output_dir.parent) as staging:
        out = Path(staging) / "run"
        out.mkdir()
        figs = out / "figures"
        figs.mkdir()

        plot_convergence(conv_1b, conv_3a, conv_3b, figs / "reconstruction-convergence.png")
        plot_matched_overlays(
            bundle_1b, bundle_3a, bundle_3b,
            s_1b_rows, s_3a_rows, s_3b_rows,
            sum_1b["nearest_median_mse_sample_id"],
            sum_3a["nearest_median_mse_sample_id"],
            sum_3b["nearest_median_mse_sample_id"],
            figs / "matched-overlays.png",
        )
        plot_distributions(matched_rows, figs / "metric-distributions.png")

        save_csv(out / "matched_e3_pairs.csv", matched_rows)
        save_json(out / "comparison_summary.json", {
            "matched_pairs": len(matched_rows),
            "patients": len({r["patient_id"] for r in matched_rows}),
            "compatibility_verified": True,
            "overlay_selection_rule": "Nearest median MSE per case (pre-committed before viewing figures)",
            "comparability_note": (
                "E1-B, E3-A, and E3-B share the exact starting CNN checkpoint, seed=2026, batch_size=1, local_steps=1, "
                "Rounds 1-3 client schedule, all 30 reference windows across 21 patients, analytical iDLG label recovery "
                "from head.bias, and identical gradient-matching budget (3 restarts x 800 Adam + 5x50 L-BFGS)."
            ),
            "E1-B": {**sum_1b, "scorer_summary": score_1b, "utility_resource": ur_rows.get("E1-B")},
            "E3-A": {**sum_3a, "scorer_summary": score_3a, "utility_resource": ur_rows.get("E3-A")},
            "E3-B": {**sum_3b, "scorer_summary": score_3b, "utility_resource": ur_rows.get("E3-B")},
        })
        out.rename(args.output_dir)

    print(f"Saved Experiment 3 privacy comparison to {args.output_dir}")


if __name__ == "__main__":
    main()
