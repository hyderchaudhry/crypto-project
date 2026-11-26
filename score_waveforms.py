"""Score already paired reference and comparison waveforms from a local bundle."""

import argparse
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from prepare_setup import plt, save_csv, save_json


def score_bundle(path):
    with np.load(path, allow_pickle=False) as bundle:
        reference = bundle["reference"].astype(np.float64)
        comparison = bundle["comparison"].astype(np.float64)
        samples = bundle["sample_ids"]
        patients = bundle["patient_ids"]

    if reference.ndim != 2 or reference.shape != comparison.shape or reference.shape[1] != 512:
        raise ValueError("Expected reference and comparison arrays with shape (N, 512).")
    size = len(reference)
    for label, ids in (("sample_ids", samples), ("patient_ids", patients)):
        if ids.shape != (size,) or ids.dtype.kind != "U" or np.any(ids == ""):
            raise ValueError(f"{label} must contain one nonempty string per pair.")
    if not size or len(set(samples)) != size:
        raise ValueError("Provide at least one pair and a unique ID for each pair.")
    if not np.isfinite(reference).all() or not np.isfinite(comparison).all():
        raise ValueError("Waveforms must contain only finite values.")

    mse = np.mean((reference - comparison) ** 2, axis=1)
    ref_centered = reference - reference.mean(axis=1, keepdims=True)
    cmp_centered = comparison - comparison.mean(axis=1, keepdims=True)
    denominator = np.linalg.norm(ref_centered, axis=1) * np.linalg.norm(cmp_centered, axis=1)
    defined = (np.ptp(reference, axis=1) > 0) & (np.ptp(comparison, axis=1) > 0)
    correlation = np.divide(
        np.sum(ref_centered * cmp_centered, axis=1), denominator,
        out=np.zeros(size), where=defined,
    ).clip(-1, 1)
    rows = [
        {"sample_id": str(sample), "patient_id": str(patient), "mse": float(error),
         "pearson_r": float(r) if valid else None}
        for sample, patient, error, r, valid in zip(samples, patients, mse, correlation, defined)
    ]
    summary = {
        "pairs": size,
        "patients": len(set(patients)),
        "mean_mse": float(mse.mean()),
        "mean_pearson_r": float(correlation[defined].mean()) if defined.any() else None,
        "pearson_undefined_pairs": int((~defined).sum()),
    }
    return reference, comparison, rows, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="NPZ containing already paired waveforms.")
    parser.add_argument("--units", required=True, help="Signal units shared by both waveform arrays.")
    parser.add_argument("--source", required=True, help="Provenance of the supplied pairs.")
    parser.add_argument("--plot-sample", help="Optional sample ID to plot as a waveform overlay.")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.output_dir.exists():
            raise FileExistsError("Output directory already exists. Choose a new run ID.")
        reference, comparison, rows, summary = score_bundle(args.input)
        if args.plot_sample is not None:
            ids = [row["sample_id"] for row in rows]
            index = ids.index(args.plot_sample)

        args.output_dir.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=args.output_dir.parent) as staging:
            run = Path(staging) / "run"
            run.mkdir()
            save_json(run / "config.json", {
                "input": str(args.input), "input_sha256": hashlib.sha256(args.input.read_bytes()).hexdigest(),
                "source": args.source, "signal_units": args.units, "plot_sample": args.plot_sample,
            })
            save_csv(run / "metrics.csv", rows)
            save_json(run / "metrics.json", summary)
            if args.plot_sample is not None:
                figures = run / "figures"
                figures.mkdir()
                figure, axis = plt.subplots(figsize=(8, 3), layout="constrained")
                axis.plot(reference[index], label="Reference")
                axis.plot(comparison[index], label="Comparison", linestyle="--")
                axis.set(title=f"Waveform pair {args.plot_sample}", xlabel="Sample", ylabel=args.units)
                axis.legend(frameon=False)
                figure.savefig(figures / "waveform-overlay.png", dpi=180)
                plt.close(figure)
            run.rename(args.output_dir)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    print(f"Scored {summary['pairs']} pairs from {summary['patients']} patients.")


if __name__ == "__main__":
    main()
