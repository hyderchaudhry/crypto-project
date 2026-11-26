"""Run the training side of one fixed federated ECG configuration."""

import argparse
import hashlib
import json
import multiprocessing
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch import nn

from prepare_setup import EXPERIMENT_CASES, plt, save_csv, save_json
from ecg_data import partition_indices
from ecg_federated import evaluate, federated_round, make_cnn, make_mlp, sample_clients, trainable, update_size


def client_memory_worker(connection, case, checkpoint, inputs, labels, seed, threads, lr):
    import resource
    import sys

    with connection:
        torch.set_num_threads(threads)
        torch.manual_seed(seed)
        if checkpoint is None:
            model = make_mlp()
        else:
            weights = torch.load(checkpoint, map_location="cpu", weights_only=True)["state_dict"]
            model = make_cnn(case["mode"], weights)
            del weights
        optimizer = torch.optim.SGD(trainable(model).values(), lr=lr)
        inputs, labels = torch.from_numpy(inputs), torch.from_numpy(labels)
        for _ in range(case["local_steps"]):
            optimizer.zero_grad(set_to_none=True)
            nn.functional.cross_entropy(model(inputs), labels).backward()
            optimizer.step()
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        connection.send({"peak_rss_bytes": peak if sys.platform == "darwin" else peak * 1024,
                         "platform": sys.platform, "torch_threads": threads})


def measure_client_memory(args, case, checkpoint, windows, labels, indices, lr):
    context = multiprocessing.get_context("spawn")
    receiver, sender = context.Pipe(duplex=False)
    worker = context.Process(
        target=client_memory_worker,
        args=(sender, case, checkpoint, windows[indices].numpy(), labels[indices].numpy(),
              args.seed, args.threads, lr),
    )
    with receiver, sender:
        worker.start()
        sender.close()
        worker.join(timeout=45)
        if worker.is_alive():
            worker.terminate()
            worker.join()
            raise RuntimeError("Client memory worker timed out.")
        if worker.exitcode != 0:
            raise RuntimeError(f"Client memory worker failed with status {worker.exitcode}.")
        return receiver.recv()


def run_training(args, output):
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    torch.use_deterministic_algorithms(True)
    setup = args.setup_dir
    setup_config = json.loads((setup / "config.json").read_text(encoding="utf-8"))
    model_source = Path(__file__).with_name("ecg_federated.py")
    if hashlib.sha256(model_source.read_bytes()).hexdigest() != setup_config["source_sha256"][model_source.name]:
        raise ValueError("The model source differs from the source used to build this setup.")
    partitions = (setup / "partitions.json").read_bytes()
    manifest_hash = hashlib.sha256(partitions).hexdigest()
    if manifest_hash != setup_config["partitions_sha256"]:
        raise ValueError("The setup partition manifest does not match its saved configuration.")
    manifest = json.loads(partitions)
    with np.load(setup / "dataset.npz", allow_pickle=False) as dataset:
        windows = torch.from_numpy(dataset["windows"])
        labels = torch.from_numpy(dataset["labels"])
        records = {"record_ids": dataset["record_ids"]}
    rows = partition_indices(records, manifest["partitions"])
    clients = partition_indices(records, manifest["clients"])

    case = EXPERIMENT_CASES[args.case]
    rounds = args.rounds or setup_config["federation"]["rounds"]
    participants = args.participants or setup_config["federation"]["participants_per_round"]
    learning_rate = setup_config["learning_rate"]
    checkpoint_path = setup / "checkpoints" / "shared-cnn.pt"
    if case["model"] == "mlp":
        model = make_mlp()
        starting_checkpoint = None
    else:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if checkpoint["partitions_sha256"] != manifest_hash:
            raise ValueError("The CNN checkpoint belongs to a different partition manifest.")
        model = make_cnn(case["mode"], checkpoint["state_dict"])
        starting_checkpoint = {
            "path": str(checkpoint_path),
            "sha256": hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
        }

    client_rng, data_rng = (np.random.default_rng(seed) for seed in np.random.SeedSequence(args.seed).spawn(2))
    validation = torch.from_numpy(rows["validation"])
    if args.validation_limit is not None:
        validation_rng = np.random.default_rng(args.seed)
        indices = validation_rng.permutation(len(validation))[:args.validation_limit]
        validation = validation[indices]
    initial = evaluate(model, windows, labels, validation, args.eval_batch_size)
    history = [{"round": 0, "validation_loss": initial["loss"], "accuracy": initial["accuracy"],
                "macro_f1": initial["macro_f1"]}]
    schedules = []
    client_memory = None
    for number in range(1, rounds + 1):
        selected = sample_clients(clients, participants, client_rng)
        if number == 1 and args.measure_client_memory:
            probe_rng = np.random.default_rng()
            probe_rng.bit_generator.state = data_rng.bit_generator.state
            probe = probe_rng.choice(clients[selected[0]], case["batch_size"], replace=False)
            client_memory = measure_client_memory(
                args, case, checkpoint_path if starting_checkpoint else None, windows, labels, probe, learning_rate,
            )
        summary = federated_round(
            model, windows, labels, clients, selected,
            batch_size=case["batch_size"], steps=case["local_steps"], lr=learning_rate, rng=data_rng,
        )
        schedules.append({"round": number, **summary})
        final_validation = evaluate(model, windows, labels, validation, args.eval_batch_size)
        history.append({"round": number, "validation_loss": final_validation["loss"],
                        "accuracy": final_validation["accuracy"], "macro_f1": final_validation["macro_f1"]})
        print(f"Round {number}/{rounds} · validation macro-F1 {final_validation['macro_f1']:.4f}", flush=True)

    final_test = None
    if args.evaluate_test:
        final_test = evaluate(model, windows, labels, torch.from_numpy(rows["test"]), args.eval_batch_size)
    config = {
        "case_id": args.case, **case, "seed": args.seed, "rounds": rounds, "participants": participants,
        "learning_rate": learning_rate, "setup_directory": str(setup), "partitions_sha256": manifest_hash,
        "initial_checkpoint": starting_checkpoint, "validation_limit": args.validation_limit,
        "evaluate_test": args.evaluate_test, "eval_batch_size": args.eval_batch_size, "torch_threads": args.threads,
        "measure_client_memory": args.measure_client_memory,
    }
    save_json(output / "config.json", config)
    save_json(output / "metrics.json", {
        "validation": final_validation, "test": final_test, "client_memory": client_memory, **update_size(model),
    })
    save_json(output / "rounds.json", schedules)
    save_csv(output / "metrics.csv", history)
    (output / "checkpoints").mkdir()
    torch.save({"state_dict": model.state_dict(), "config": config}, output / "checkpoints" / "final-model.pt")

    (output / "figures").mkdir()
    figure, axis = plt.subplots(figsize=(8, 3.5), layout="constrained")
    x = [row["round"] for row in history]
    axis.plot(x, [row["accuracy"] for row in history], label="Accuracy")
    axis.plot(x, [row["macro_f1"] for row in history], label="Macro-F1")
    axis.set(xlabel="Communication round", ylabel="Validation score", ylim=(0, 1), title=args.case)
    axis.legend(frameon=False)
    figure.savefig(output / "figures" / "validation.png", dpi=180)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--setup-dir", type=Path, required=True)
    parser.add_argument("--case", choices=EXPERIMENT_CASES, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--rounds", type=int)
    parser.add_argument("--participants", type=int)
    parser.add_argument("--validation-limit", type=int)
    parser.add_argument("--eval-batch-size", type=int, default=256)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--evaluate-test", action="store_true")
    parser.add_argument("--measure-client-memory", action="store_true", help="Measure one local batch in a fresh process.")
    args = parser.parse_args()
    counts = (args.rounds, args.participants, args.validation_limit, args.eval_batch_size, args.threads)
    if args.seed < 0 or any(value is not None and value < 1 for value in counts):
        parser.error("Use positive counts and a nonnegative seed.")
    if args.output_dir.exists():
        parser.error("Output directory already exists. Choose a new run ID.")
    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output_dir.parent) as staging:
        output = Path(staging) / "run"
        output.mkdir()
        run_training(args, output)
        output.rename(args.output_dir)
    print(f"Saved {args.case} training results to {args.output_dir}")


if __name__ == "__main__":
    main()
