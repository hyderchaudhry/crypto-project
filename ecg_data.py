"""Build the fixed dataset and patient-level partitions used by the experiments."""

from collections import defaultdict

import numpy as np
import wfdb

from ecg_preview import HALF_WINDOW, WINDOW_SAMPLES


LEAD = "MLII"
SAMPLE_RATE_HZ = 360
LABELS = {"N": 0, **dict.fromkeys(("L", "R", "A", "a", "J", "S", "V", "E", "F", "e", "j"), 1)}
PATIENT_BY_RECORD = {"202": "201"}
SPLIT_PATIENTS = {"train": 26, "validation": 9, "test": 10}
CLIENT_COUNT = 20


def prepare_dataset(data_dir, seed):
    windows, labels, record_ids, centers = [], [], [], []
    excluded_records = {}
    patients = defaultdict(list)
    offsets = np.arange(-HALF_WINDOW, HALF_WINDOW)
    record_list = (data_dir / "RECORDS").read_text(encoding="utf-8").split()
    if len(record_list) != 48 or len(set(record_list)) != 48:
        raise ValueError("Expected 48 distinct MIT-BIH v1.0.0 records.")

    for record_id in record_list:
        path = str(data_dir / record_id)
        header = wfdb.rdheader(path)
        if LEAD not in header.sig_name:
            excluded_records[record_id] = f"{LEAD} unavailable"
            continue
        if header.fs != SAMPLE_RATE_HZ:
            raise ValueError(f"Unexpected sample rate in record {record_id}: {header.fs}")

        record = wfdb.rdrecord(path, channels=[header.sig_name.index(LEAD)])
        annotations = wfdb.rdann(path, "atr")
        selected = [
            (center, LABELS[symbol])
            for center, symbol in zip(annotations.sample, annotations.symbol)
            if symbol in LABELS and HALF_WINDOW <= center <= header.sig_len - HALF_WINDOW
        ]
        if not selected:
            excluded_records[record_id] = "No eligible beat annotations"
            continue
        samples, classes = np.asarray(selected, dtype=np.int32).T
        values = record.p_signal[samples[:, None] + offsets, 0].astype(np.float32)
        finite = np.isfinite(values).all(axis=1)
        if not finite.any():
            excluded_records[record_id] = "No finite windows"
            continue
        windows.append(values[finite])
        labels.append(classes[finite])
        record_ids.extend([record_id] * int(finite.sum()))
        centers.append(samples[finite])
        patients[PATIENT_BY_RECORD.get(record_id, record_id)].append(record_id)

    patient_ids = np.random.default_rng(seed).permutation(sorted(patients)).tolist()
    if len(patient_ids) != sum(SPLIT_PATIENTS.values()):
        raise ValueError(f"Unexpected eligible patient count: {len(patient_ids)}")

    partitions = {}
    offset = 0
    for split, count in SPLIT_PATIENTS.items():
        subjects = patient_ids[offset:offset + count]
        partitions[split] = sorted(record for subject in subjects for record in patients[subject])
        offset += count

    train_patients = patient_ids[:SPLIT_PATIENTS["train"]]
    clients = {
        f"client-{index + 1:02d}": sorted(
            record for subject in train_patients[index::CLIENT_COUNT] for record in patients[subject]
        )
        for index in range(CLIENT_COUNT)
    }

    dataset = {
        "windows": np.concatenate(windows).reshape(-1, 1, WINDOW_SAMPLES),
        "labels": np.concatenate(labels).astype(np.int64),
        "record_ids": np.asarray(record_ids),
        "annotation_samples": np.concatenate(centers),
    }
    rows = partition_indices(dataset, partitions)
    for split, indices in rows.items():
        if len(np.unique(dataset["labels"][indices])) != 2:
            raise ValueError(f"The {split} partition must contain both classes.")

    windows = dataset["windows"]
    train_windows = windows[rows["train"]]
    mean = float(train_windows.mean(dtype=np.float64))
    std = float(train_windows.std(dtype=np.float64))
    if not np.isfinite(std) or std <= 0:
        raise ValueError("Training windows must have positive, finite variance.")
    windows -= mean
    windows /= std

    manifest = {
        "partitions": partitions,
        "patients": dict(patients),
        "clients": clients,
        "excluded_records": excluded_records,
        "normalization": {"mean_mv": mean, "std_mv": std, "fit_on": "train"},
    }
    return dataset, manifest


def partition_indices(dataset, groups):
    """Resolve record memberships to row indices in a saved dataset."""
    return {
        name: np.flatnonzero(np.isin(dataset["record_ids"], records))
        for name, records in groups.items()
    }
