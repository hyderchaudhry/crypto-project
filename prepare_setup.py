"""Prepare the shared dataset, train the reference CNN, and verify federation."""

import argparse
import csv
import hashlib
import json
import os
import platform
from pathlib import Path
from tempfile import TemporaryDirectory


# Configure a headless plotting cache inside the workspace when run in Codex.
os.environ.setdefault("MPLCONFIGDIR", str(Path("outputs/.matplotlib").resolve()))

import matplotlib
import numpy as np
import torch
import wfdb
from torch import nn

from ecg_data import CLIENT_COUNT, LABELS, LEAD, SAMPLE_RATE_HZ, partition_indices, prepare_dataset
from ecg_federated import evaluate, federated_round, make_cnn, make_mlp, sample_clients, update_size

matplotlib.use("Agg")
from matplotlib import pyplot as plt


PARTICIPANTS = 10
ROUNDS = 30
LEARNING_RATE = 0.01
EXPECTED_PARAMETERS = {"full": 2354, "adapter": 618, "head": 66}
EXPERIMENT_CASES = {
    "E1-A": {"model": "mlp", "mode": "full", "batch_size": 1, "local_steps": 1},
    "E1-B": {"model": "cnn", "mode": "full", "batch_size": 1, "local_steps": 1},
    "E2-A": {"model": "cnn", "mode": "full", "batch_size": 4, "local_steps": 1},
    "E2-B": {"model": "cnn", "mode": "full", "batch_size": 4, "local_steps": 5},
    "E3-A": {"model": "cnn", "mode": "adapter", "batch_size": 1, "local_steps": 1},
    "E3-B": {"model": "cnn", "mode": "head", "batch_size": 1, "local_steps": 1},
}


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def save_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def pretrain(windows, labels, splits, epochs, batch_size, seed, checkpoint, manifest_hash):
    model = make_cnn("full")
    optimizer = torch.optim.SGD(model.parameters(), lr=LEARNING_RATE)
    generator = torch.Generator().manual_seed(seed)
    train = torch.from_numpy(splits["train"])
    validation = torch.from_numpy(splits["validation"])
    train_labels = labels[train]
    class_weights = torch.bincount(train_labels).double().reciprocal()
    sampling_weights = class_weights[train_labels]
    history = []
    best = None
    for epoch in range(1, epochs + 1):
        model.train()
        sampled = train[torch.multinomial(sampling_weights, len(train), replacement=True, generator=generator)]
        train_loss = 0.0
        for batch in sampled.split(batch_size):
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(model(windows[batch]), labels[batch])
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(batch)

        metrics = evaluate(model, windows, labels, validation, batch_size)
        history.append({
            "epoch": epoch,
            "train_loss": train_loss / len(train),
            "validation_loss": metrics["loss"],
            "validation_accuracy": metrics["accuracy"],
            "validation_macro_f1": metrics["macro_f1"],
        })
        if best is None or metrics["macro_f1"] > best["macro_f1"]:
            best = {"epoch": epoch, **metrics}
            torch.save({
                "model": "TinyCNN",
                "state_dict": model.state_dict(),
                "seed": seed,
                "epoch": epoch,
                "partitions_sha256": manifest_hash,
            }, checkpoint)
        print(f"Epoch {epoch}/{epochs} · validation macro-F1 {metrics['macro_f1']:.4f}", flush=True)
    return history, best


def federation_checks(windows, labels, client_rows, state, seed):
    rng = np.random.default_rng(seed)
    selected = sample_clients(client_rows, PARTICIPANTS, rng)
    inputs = windows[:4]
    reference = make_cnn("full", state).eval()
    with torch.no_grad():
        reference_logits = reference(inputs)
    sizes = {}
    for mode, expected in EXPECTED_PARAMETERS.items():
        model = make_cnn(mode, state).eval()
        sizes[mode] = update_size(model)
        if sizes[mode] != {"trainable_parameters": expected, "payload_bytes": expected * 4}:
            raise ValueError(f"Unexpected update size for {mode}: {sizes[mode]}")
        with torch.no_grad():
            torch.testing.assert_close(model(inputs), reference_logits, rtol=0, atol=0)

    checks = []
    for case_id, case in EXPERIMENT_CASES.items():
        torch.manual_seed(seed)
        mode = case["mode"]
        model = make_mlp() if case["model"] == "mlp" else make_cnn(mode, state)
        before = {name: parameter.detach().clone() for name, parameter in model.named_parameters()}
        summary = federated_round(
            model, windows, labels, client_rows, selected,
            batch_size=case["batch_size"], steps=case["local_steps"],
            lr=LEARNING_RATE, rng=np.random.default_rng(seed),
        )
        changed = []
        for name, parameter in model.named_parameters():
            if not torch.equal(before[name], parameter):
                if not parameter.requires_grad or not torch.isfinite(parameter).all():
                    raise ValueError(f"Invalid update for {case_id}: {name}")
                changed.append(name)
        if not changed:
            raise ValueError(f"No parameters changed in the {case_id} federation check.")
        checks.append({"case_id": case_id, "mode": mode, **summary, "changed_tensors": changed})
    return sizes, checks


def save_curves(history, path):
    epochs = [row["epoch"] for row in history]
    figure, (loss, utility) = plt.subplots(1, 2, figsize=(8.5, 3.5), layout="constrained")
    loss.plot(epochs, [row["train_loss"] for row in history], "o-", label="Training")
    loss.plot(epochs, [row["validation_loss"] for row in history], "s-", label="Validation")
    utility.plot(epochs, [row["validation_accuracy"] for row in history], "o-", label="Accuracy")
    utility.plot(epochs, [row["validation_macro_f1"] for row in history], "s-", label="Macro-F1")
    for axis, title in ((loss, "Cross-entropy"), (utility, "Validation utility")):
        axis.set(title=title, xlabel="Epoch", xticks=epochs)
        axis.grid(axis="y", alpha=0.25)
        axis.legend(frameon=False)
    utility.set_ylim(0, 1)
    figure.savefig(path, dpi=180)
    plt.close(figure)


def build_setup(args, run):
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    torch.use_deterministic_algorithms(True)
    dataset, manifest = prepare_dataset(args.data_dir, args.seed)
    splits = partition_indices(dataset, manifest["partitions"])
    clients = partition_indices(dataset, manifest["clients"])
    if len(clients) != CLIENT_COUNT or any(len(rows) < 4 for rows in clients.values()):
        raise ValueError("Expected 20 clients with at least four windows each.")
    if not np.array_equal(np.sort(np.concatenate(list(clients.values()))), splits["train"]):
        raise ValueError("Every training window must belong to exactly one client.")
    print(f"Prepared {len(dataset['labels']):,} windows across {len(manifest['patients'])} patients.", flush=True)

    save_json(run / "partitions.json", manifest)
    manifest_hash = hashlib.sha256((run / "partitions.json").read_bytes()).hexdigest()
    np.savez(run / "dataset.npz", **dataset)
    config = {
        "dataset": "MIT-BIH Arrhythmia Database v1.0.0",
        "data_directory": str(args.data_dir),
        "seed": args.seed,
        "lead": LEAD,
        "sample_rate_hz": SAMPLE_RATE_HZ,
        "annotation_to_class": LABELS,
        "input_shape": list(dataset["windows"].shape[1:]),
        "partitions_sha256": manifest_hash,
        "pretrain_epochs": args.epochs,
        "pretrain_batch_size": args.batch_size,
        "pretrain_sampling": "Inverse class-frequency sampling with replacement on the training split",
        "optimizer": "SGD",
        "loss": "cross-entropy",
        "learning_rate": LEARNING_RATE,
        "device": "cpu",
        "torch_threads": args.threads,
        "versions": {
            "python": platform.python_version(), "torch": str(torch.__version__), "numpy": np.__version__,
            "wfdb": wfdb.__version__, "matplotlib": matplotlib.__version__,
        },
        "federation": {"clients": CLIENT_COUNT, "participants_per_round": PARTICIPANTS, "rounds": ROUNDS},
        "experiment_cases": EXPERIMENT_CASES,
        "source_sha256": {
            name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
            for name in ("prepare_setup.py", "ecg_data.py", "ecg_federated.py", "ecg_preview.py")
        },
    }
    save_json(run / "config.json", config)
    save_csv(run / "class-counts.csv", [
        {"group": name, "windows": len(rows), "class_0": int((dataset["labels"][rows] == 0).sum()),
         "class_1": int((dataset["labels"][rows] == 1).sum())}
        for name, rows in {**splits, **clients}.items()
    ])

    windows = torch.from_numpy(dataset["windows"])
    labels = torch.from_numpy(dataset["labels"])
    checkpoint = run / "checkpoints" / "shared-cnn.pt"
    checkpoint.parent.mkdir()
    history, best = pretrain(windows, labels, splits, args.epochs, args.batch_size, args.seed,
                             checkpoint, manifest_hash)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)["state_dict"]
    sizes, checks = federation_checks(windows, labels, clients, state, args.seed)
    save_json(run / "metrics.json", {"best_validation": best, "update_sizes": sizes, "federation_checks": checks})
    save_csv(run / "metrics.csv", history)
    (run / "figures").mkdir()
    save_curves(history, run / "figures" / "pretraining.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw/mitdb"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.threads) < 1 or args.seed < 0:
        parser.error("Use positive epochs, batch size, and threads, with a nonnegative seed.")
    if args.output_dir.exists():
        parser.error("Output directory already exists. Choose a new run ID.")
    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output_dir.parent) as staging:
        run = Path(staging) / "run"
        run.mkdir()
        build_setup(args, run)
        run.rename(args.output_dir)
    print(f"Saved the verified setup to {args.output_dir}")


if __name__ == "__main__":
    main()
