"""Save a labeled MIT-BIH ECG window for visual inspection."""

import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
import numpy as np
import wfdb

matplotlib.use("Agg")
from matplotlib import pyplot as plt


WINDOW_SAMPLES = 512
HALF_WINDOW = WINDOW_SAMPLES // 2


def extract_window(record_path, lead, symbol):
    """Return the first full window around an annotation with the requested symbol."""
    header = wfdb.rdheader(str(record_path))
    if lead not in header.sig_name:
        raise ValueError(f"Lead {lead!r} is unavailable. Choose from {', '.join(header.sig_name)}.")

    annotations = wfdb.rdann(str(record_path), "atr")
    for sample, label in zip(annotations.sample, annotations.symbol):
        if label == symbol and HALF_WINDOW <= sample <= header.sig_len - HALF_WINDOW:
            center = int(sample)
            break
    else:
        raise ValueError(f"No {symbol!r} annotation has a complete {WINDOW_SAMPLES}-sample window.")

    start = center - HALF_WINDOW
    stop = center + HALF_WINDOW
    record = wfdb.rdrecord(
        str(record_path),
        sampfrom=start,
        sampto=stop,
        channels=[header.sig_name.index(lead)],
    )
    window = record.p_signal.T
    if window.shape != (1, WINDOW_SAMPLES) or not np.isfinite(window).all():
        raise ValueError("The selected ECG window has missing or invalid signal values.")

    config = {
        "dataset": "MIT-BIH Arrhythmia Database v1.0.0",
        "record_id": header.record_name,
        "lead": lead,
        "annotation_symbol": symbol,
        "annotation_sample": center,
        "window_start_sample": start,
        "window_end_sample_exclusive": stop,
        "sample_rate_hz": record.fs,
        "signal_unit": record.units[0],
        "input_shape": list(window.shape),
        "selection": "First matching annotation with a full window",
        "normalization": "None (physical units from the record header)",
    }
    return window, config


def save_run(output_dir, window, config):
    if output_dir.exists():
        raise FileExistsError(f"Output directory already exists: {output_dir}. Choose a new run ID.")

    center = config["annotation_sample"]
    samples = np.arange(config["window_start_sample"], config["window_end_sample_exclusive"])
    time_seconds = (samples - center) / config["sample_rate_hz"]
    amplitude = window[0]

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir.parent) as temp_dir:
        run = Path(temp_dir) / "run"
        figures = run / "figures"
        figures.mkdir(parents=True)
        (run / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        with (run / "window.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["sample_index", "seconds_from_annotation", "amplitude", "is_annotation"])
            for sample, time, value in zip(samples, time_seconds, amplitude):
                writer.writerow([sample, time, value, int(sample == center)])

        figure, axes = plt.subplots(figsize=(8.5, 3.6), layout="constrained")
        axes.plot(time_seconds, amplitude, color="#145b70", linewidth=1.6)
        axes.axvline(0, color="#a84624", linestyle="--", linewidth=1.2,
                     label=f"Annotation {config['annotation_symbol']} · sample {center}")
        axes.set(
            title=f"MIT-BIH record {config['record_id']} · {config['lead']}",
            xlabel="Time from annotation (s)",
            ylabel=f"Amplitude ({config['signal_unit']})",
        )
        axes.grid(axis="y", alpha=0.25)
        axes.legend(loc="upper right", frameon=False)
        try:
            figure.savefig(figures / "ecg-window.png", dpi=180)
        finally:
            plt.close(figure)
        run.rename(output_dir)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw/mitdb"))
    parser.add_argument("--record", required=True, help="Local MIT-BIH record ID, such as 100.")
    parser.add_argument("--lead", required=True, help="Lead name exactly as shown in the record header.")
    parser.add_argument("--symbol", default="N", help="Raw reference annotation symbol (default N).")
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory for this run.")
    args = parser.parse_args()
    try:
        window, config = extract_window(args.data_dir / args.record, args.lead, args.symbol)
        save_run(args.output_dir, window, config)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"Saved {config['lead']} window for record {config['record_id']} at {args.output_dir}")


if __name__ == "__main__":
    main()
