"""Reconstruct single-client ECG windows via gradient inversion for Experiment 3."""

import argparse
import hashlib
import json
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch import nn

from ecg_data import partition_indices
from ecg_federated import federated_round, make_cnn, sample_clients, trainable
from prepare_setup import EXPERIMENT_CASES, save_csv, save_json


def extract_client_update(model, inputs, targets, lr):
    """Simulate one client SGD step and return parameter deltas and head.bias gradient."""
    model.eval()
    original = trainable(model)
    local = deepcopy(model).train()
    local_params = trainable(local)
    optimizer = torch.optim.SGD(local_params.values(), lr=lr)
    optimizer.zero_grad(set_to_none=True)
    loss = nn.functional.cross_entropy(local(inputs), targets)
    loss.backward()
    optimizer.step()

    deltas_by_name = {
        name: (local_params[name] - original[name]).detach().clone()
        for name in original
    }
    if "head.bias" not in deltas_by_name:
        raise ValueError("Expected 'head.bias' among trainable parameters for iDLG label recovery.")
    delta_flat = torch.cat([d.reshape(-1) for d in deltas_by_name.values()])
    grad_flat = -delta_flat / lr
    head_bias_grad = -deltas_by_name["head.bias"] / lr
    return deltas_by_name, delta_flat, grad_flat, head_bias_grad


def compute_metrics(x_true, x_hat):
    """Compute MSE and Pearson r between a true and reconstructed 512-sample window."""
    xr = x_true.detach().squeeze().numpy().astype(np.float64)
    xh = x_hat.detach().squeeze().numpy().astype(np.float64)
    mse = float(np.mean((xr - xh) ** 2))
    if np.ptp(xr) <= 0 or np.ptp(xh) <= 0:
        pearson_r = None
    else:
        pearson_r = float(np.clip(np.corrcoef(xr, xh)[0, 1], -1.0, 1.0))
    return mse, pearson_r


def gradient_matching_loss(model, params, x_hat, y_inferred, g_flat, g_norm_sq, cos_weight):
    """Compute normalized L2 + cosine gradient matching objective over trainable parameters."""
    logits = model(x_hat)
    loss = nn.functional.cross_entropy(logits, y_inferred)
    g_hat = torch.autograd.grad(loss, params, create_graph=True)
    gh_flat = torch.cat([g.reshape(-1) for g in g_hat])
    rel_l2 = (gh_flat - g_flat).pow(2).sum() / (g_norm_sq + 1e-12)
    cos_dist = 1.0 - nn.functional.cosine_similarity(gh_flat, g_flat, dim=0)
    total = rel_l2 + cos_weight * cos_dist
    return total, rel_l2, cos_dist


def invert_single_update(
    model,
    x_true,
    g_flat,
    head_bias_grad,
    *,
    restarts,
    adam_steps,
    adam_lr,
    lbfgs_steps,
    lbfgs_max_iter,
    cos_weight,
    init_std,
    log_every,
    base_seed,
):
    """Run multi-restart Adam + L-BFGS gradient inversion using only the client update."""
    model.eval()
    params = list(trainable(model).values())
    g_norm_sq = g_flat.pow(2).sum()
    if not torch.isfinite(g_flat).all() or float(g_norm_sq.sqrt().item()) <= 1e-12:
        return None, None, None, "zero_or_nonfinite_gradient"

    # Analytical iDLG label inference from head.bias gradient.
    inferred_label = int(torch.argmin(head_bias_grad).item())
    y_inferred = torch.tensor([inferred_label], dtype=torch.long)

    best_result = None
    for restart in range(restarts):
        gen = torch.Generator().manual_seed(base_seed + restart)
        x_hat = (init_std * torch.randn(x_true.shape, generator=gen, dtype=x_true.dtype)).requires_grad_(True)
        optimizer = torch.optim.Adam([x_hat], lr=adam_lr)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=adam_steps, eta_min=1e-4)

        trace = []
        best_restart_obj = float("inf")
        best_restart_x = x_hat.detach().clone()

        for step in range(adam_steps):
            optimizer.zero_grad()
            total, rel_l2, cos_dist = gradient_matching_loss(
                model, params, x_hat, y_inferred, g_flat, g_norm_sq, cos_weight
            )
            if step % log_every == 0 or step == adam_steps - 1:
                mse, r = compute_metrics(x_true, x_hat)
                trace.append({
                    "iteration": step,
                    "phase": "adam",
                    "objective": float(total.detach().item()),
                    "grad_rel_l2": float(rel_l2.detach().item()),
                    "grad_cosine_dist": float(cos_dist.detach().item()),
                    "waveform_mse": mse,
                    "waveform_pearson_r": r,
                })
            obj_val = float(total.detach().item())
            if np.isfinite(obj_val) and obj_val < best_restart_obj:
                best_restart_obj = obj_val
                best_restart_x = x_hat.detach().clone()
            total.backward()
            optimizer.step()
            scheduler.step()

        with torch.no_grad():
            x_hat.copy_(best_restart_x)

        if lbfgs_steps > 0:
            lbfgs = torch.optim.LBFGS([x_hat], lr=0.5, max_iter=lbfgs_max_iter, line_search_fn="strong_wolfe")
            for l_step in range(1, lbfgs_steps + 1):
                def closure():
                    lbfgs.zero_grad()
                    total, _, _ = gradient_matching_loss(
                        model, params, x_hat, y_inferred, g_flat, g_norm_sq, cos_weight
                    )
                    total.backward()
                    return total

                try:
                    lbfgs.step(closure)
                except RuntimeError:
                    break

                if not torch.isfinite(x_hat).all():
                    with torch.no_grad():
                        x_hat.copy_(best_restart_x)
                    break

                total, rel_l2, cos_dist = gradient_matching_loss(
                    model, params, x_hat, y_inferred, g_flat, g_norm_sq, cos_weight
                )
                obj_val = float(total.detach().item())
                if np.isfinite(obj_val) and obj_val <= best_restart_obj:
                    best_restart_obj = obj_val
                    best_restart_x = x_hat.detach().clone()
                else:
                    with torch.no_grad():
                        x_hat.copy_(best_restart_x)

                mse, r = compute_metrics(x_true, best_restart_x)
                trace.append({
                    "iteration": adam_steps + l_step * lbfgs_max_iter,
                    "phase": "lbfgs",
                    "objective": best_restart_obj,
                    "grad_rel_l2": float(rel_l2.detach().item()),
                    "grad_cosine_dist": float(cos_dist.detach().item()),
                    "waveform_mse": mse,
                    "waveform_pearson_r": r,
                })

        if best_result is None or best_restart_obj < best_result["objective"]:
            best_result = {
                "x_hat": best_restart_x,
                "objective": best_restart_obj,
                "inferred_label": inferred_label,
                "restart": restart,
                "trace": trace,
            }

    if best_result is None or not torch.isfinite(best_result["x_hat"]).all():
        return None, None, None, "nonfinite_reconstruction"
    return best_result["x_hat"], best_result, inferred_label, "ok"


def run_reconstruction(args, output):
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    torch.use_deterministic_algorithms(True)

    setup = args.setup_dir
    setup_config = json.loads((setup / "config.json").read_text(encoding="utf-8"))
    partitions_bytes = (setup / "partitions.json").read_bytes()
    manifest_hash = hashlib.sha256(partitions_bytes).hexdigest()
    if manifest_hash != setup_config["partitions_sha256"]:
        raise ValueError("Setup partition manifest hash mismatch.")
    manifest = json.loads(partitions_bytes)

    aliases = json.loads(args.aliases_path.read_text(encoding="utf-8"))["subject_to_alias"]

    with np.load(setup / "dataset.npz", allow_pickle=False) as dataset:
        windows = torch.from_numpy(dataset["windows"])
        labels = torch.from_numpy(dataset["labels"])
        record_ids = dataset["record_ids"]
    clients = partition_indices({"record_ids": record_ids}, manifest["clients"])

    case = EXPERIMENT_CASES[args.case]
    if case["model"] != "cnn" or case["batch_size"] != 1 or case["local_steps"] != 1:
        raise ValueError("Experiment 3 reconstruction expects TinyCNN with batch_size=1, local_steps=1.")
    lr = setup_config["learning_rate"]
    checkpoint_path = setup / "checkpoints" / "shared-cnn.pt"
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model = make_cnn(case["mode"], ckpt["state_dict"])
    starting_checkpoint = {
        "path": str(checkpoint_path),
        "sha256": hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
    }

    client_rng, data_rng = (np.random.default_rng(s) for s in np.random.SeedSequence(args.seed).spawn(2))
    target_rounds = sorted(set(args.rounds))
    max_round = max(target_rounds)
    participants = setup_config["federation"]["participants_per_round"]

    references = []
    comparisons = []
    sample_ids = []
    patient_ids = []
    attempted_sample_ids = []
    attempt_rows = []
    convergence_rows = []

    for round_num in range(1, max_round + 1):
        selected = sample_clients(clients, participants, client_rng)

        if round_num in target_rounds:
            probe_rng = np.random.default_rng()
            probe_rng.bit_generator.state = data_rng.bit_generator.state
            round_indices = [int(probe_rng.choice(clients[c], 1, replace=False)[0]) for c in selected]

            for pos, (client_id, idx) in enumerate(zip(selected, round_indices)):
                rec = str(record_ids[idx])
                subj = "201" if rec == "202" else rec
                patient_alias = aliases[subj]
                sample_id = f"r{round_num:02d}-{client_id}-{patient_alias}-idx{idx:06d}"
                attempted_sample_ids.append(sample_id)

                x_true = windows[idx:idx + 1]
                y_true = labels[idx:idx + 1]
                _, delta_flat, grad_flat, head_bias_grad = extract_client_update(model, x_true, y_true, lr)
                grad_norm = float(grad_flat.norm().item())
                delta_norm = float(delta_flat.norm().item())

                x_hat, result, inferred_label, status = invert_single_update(
                    model,
                    x_true,
                    grad_flat,
                    head_bias_grad,
                    restarts=args.restarts,
                    adam_steps=args.adam_steps,
                    adam_lr=args.adam_lr,
                    lbfgs_steps=args.lbfgs_steps,
                    lbfgs_max_iter=args.lbfgs_max_iter,
                    cos_weight=args.cos_weight,
                    init_std=args.init_std,
                    log_every=args.log_every,
                    base_seed=args.seed * 1000 + round_num * 100 + pos * 10,
                )

                if status == "ok":
                    mse, pearson_r = compute_metrics(x_true, x_hat)
                    references.append(x_true.squeeze().numpy().astype(np.float32))
                    comparisons.append(x_hat.squeeze().numpy().astype(np.float32))
                    sample_ids.append(sample_id)
                    patient_ids.append(patient_alias)
                    for row in result["trace"]:
                        convergence_rows.append({
                            "sample_id": sample_id,
                            "round": round_num,
                            "patient_id": patient_alias,
                            **row,
                        })
                    attempt_rows.append({
                        "sample_id": sample_id,
                        "round": round_num,
                        "client_id": client_id,
                        "dataset_index": idx,
                        "patient_id": patient_alias,
                        "true_label": int(y_true.item()),
                        "inferred_label": inferred_label,
                        "label_recovered": int(inferred_label == int(y_true.item())),
                        "grad_norm": grad_norm,
                        "delta_norm": delta_norm,
                        "final_objective": result["objective"],
                        "best_restart": result["restart"],
                        "status": status,
                        "mse": mse,
                        "pearson_r": pearson_r,
                    })
                    r_str = f"{pearson_r:.4f}" if pearson_r is not None else "nan"
                    print(
                        f"[{args.case}] {sample_id} y={y_true.item()}->{inferred_label} "
                        f"obj={result['objective']:.4e} mse={mse:.6f} r={r_str}",
                        flush=True,
                    )
                else:
                    attempt_rows.append({
                        "sample_id": sample_id,
                        "round": round_num,
                        "client_id": client_id,
                        "dataset_index": idx,
                        "patient_id": patient_alias,
                        "true_label": int(y_true.item()),
                        "inferred_label": None,
                        "label_recovered": 0,
                        "grad_norm": grad_norm,
                        "delta_norm": delta_norm,
                        "final_objective": None,
                        "best_restart": None,
                        "status": status,
                        "mse": None,
                        "pearson_r": None,
                    })
                    print(f"[{args.case}] {sample_id} FAILED ({status})", flush=True)

        federated_round(
            model, windows, labels, clients, selected,
            batch_size=case["batch_size"], steps=case["local_steps"], lr=lr, rng=data_rng,
        )

    ref_arr = np.asarray(references, dtype=np.float32)
    cmp_arr = np.asarray(comparisons, dtype=np.float32)
    sample_arr = np.asarray(sample_ids, dtype=np.str_)
    patient_arr = np.asarray(patient_ids, dtype=np.str_)
    np.savez(
        output / "paired_waveforms.npz",
        reference=ref_arr,
        comparison=cmp_arr,
        sample_ids=sample_arr,
        patient_ids=patient_arr,
    )

    ok_rows = [r for r in attempt_rows if r["status"] == "ok"]
    mse_vals = np.asarray([r["mse"] for r in ok_rows], dtype=np.float64)
    r_vals = np.asarray([r["pearson_r"] for r in ok_rows if r["pearson_r"] is not None], dtype=np.float64)
    median_mse = float(np.median(mse_vals)) if len(mse_vals) else None
    nearest_median_id = (
        min(ok_rows, key=lambda r: abs(r["mse"] - median_mse))["sample_id"]
        if ok_rows and median_mse is not None
        else None
    )

    trainable_names = list(trainable(model).keys())
    config = {
        "case_id": args.case,
        **case,
        "trainable_parameter_names": trainable_names,
        "seed": args.seed,
        "target_rounds": target_rounds,
        "learning_rate": lr,
        "setup_directory": str(setup),
        "partitions_sha256": manifest_hash,
        "initial_checkpoint": starting_checkpoint,
        "signal_units": "standardized_mlii_zscore",
        "normalization": manifest["normalization"],
        "label_assumption": "Analytical iDLG label recovery from head.bias gradient (argmin_c g_head_bias[c]); true label not supplied to attacker.",
        "attack_method": f"Gradient matching on {case['mode']} trainable parameters (normalized L2 + {args.cos_weight} * cosine distance) with Adam + L-BFGS polish",
        "budget": {
            "restarts": args.restarts,
            "adam_steps": args.adam_steps,
            "adam_lr": args.adam_lr,
            "lbfgs_steps": args.lbfgs_steps,
            "lbfgs_max_iter_per_step": args.lbfgs_max_iter,
            "cos_weight": args.cos_weight,
            "init_std": args.init_std,
        },
        "attempted_sample_ids": attempted_sample_ids,
        "torch_threads": args.threads,
    }
    summary = {
        "case_id": args.case,
        "attempted_pairs": len(attempted_sample_ids),
        "valid_pairs": len(ok_rows),
        "failed_pairs": len(attempted_sample_ids) - len(ok_rows),
        "missing_pairs": 0,
        "patients": len(set(patient_ids)),
        "label_recovery_correct": sum(r["label_recovered"] for r in ok_rows),
        "label_recovery_total": len(ok_rows),
        "mean_mse": float(mse_vals.mean()) if len(mse_vals) else None,
        "median_mse": median_mse,
        "iqr_mse": float(np.percentile(mse_vals, 75) - np.percentile(mse_vals, 25)) if len(mse_vals) else None,
        "min_mse": float(mse_vals.min()) if len(mse_vals) else None,
        "max_mse": float(mse_vals.max()) if len(mse_vals) else None,
        "mean_pearson_r": float(r_vals.mean()) if len(r_vals) else None,
        "median_pearson_r": float(np.median(r_vals)) if len(r_vals) else None,
        "iqr_pearson_r": float(np.percentile(r_vals, 75) - np.percentile(r_vals, 25)) if len(r_vals) else None,
        "min_pearson_r": float(r_vals.min()) if len(r_vals) else None,
        "max_pearson_r": float(r_vals.max()) if len(r_vals) else None,
        "pearson_undefined_pairs": sum(1 for r in ok_rows if r["pearson_r"] is None),
        "nearest_median_mse_sample_id": nearest_median_id,
    }
    save_json(output / "config.json", config)
    save_json(output / "summary.json", summary)
    save_csv(output / "attempts.csv", attempt_rows)
    if convergence_rows:
        save_csv(output / "convergence.csv", convergence_rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--setup-dir", type=Path, default=Path("outputs/runs/setup/mitdb-v1-seed2026-cnn"))
    parser.add_argument("--aliases-path", type=Path, default=Path("outputs/local-metadata/mitdb-patient-aliases.json"))
    parser.add_argument("--case", choices=("E3-A", "E3-B"), required=True)
    parser.add_argument("--rounds", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--restarts", type=int, default=3)
    parser.add_argument("--adam-steps", type=int, default=800)
    parser.add_argument("--adam-lr", type=float, default=0.05)
    parser.add_argument("--lbfgs-steps", type=int, default=5)
    parser.add_argument("--lbfgs-max-iter", type=int, default=50)
    parser.add_argument("--cos-weight", type=float, default=0.5)
    parser.add_argument("--init-std", type=float, default=0.5)
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    if args.output_dir.exists():
        parser.error("Output directory already exists. Choose a new run ID.")
    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output_dir.parent) as staging:
        output = Path(staging) / "run"
        output.mkdir()
        run_reconstruction(args, output)
        output.rename(args.output_dir)
    print(f"Saved {args.case} reconstructions to {args.output_dir}")


if __name__ == "__main__":
    main()
