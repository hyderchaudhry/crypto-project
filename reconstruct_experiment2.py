"""Reconstruct multi-window client batches via unrolled update inversion for Experiment 2."""

import argparse
import hashlib
import itertools
import json
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch import nn
from torch.func import functional_call

from ecg_data import partition_indices
from ecg_federated import federated_round, make_cnn, sample_clients, trainable
from prepare_setup import EXPERIMENT_CASES, save_csv, save_json

PERMS_4 = list(itertools.permutations(range(4)))


def extract_client_batch_update(model, inputs, targets, *, steps, lr):
    """Simulate a client's multi-step local SGD update and return the parameter delta."""
    model.eval()
    original = trainable(model)
    local = deepcopy(model).train()
    local_params = trainable(local)
    optimizer = torch.optim.SGD(local_params.values(), lr=lr)
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        loss = nn.functional.cross_entropy(local(inputs), targets)
        loss.backward()
        optimizer.step()

    delta_flat = torch.cat([
        (local_params[name] - original[name]).detach().reshape(-1)
        for name in original
    ])
    return delta_flat


def pair_batch_min_mse(x_true, x_hat):
    """Pair 4 reconstructed windows to 4 reference windows via exact minimum-MSE assignment."""
    xr = x_true.detach().squeeze(1).numpy().astype(np.float64)
    xh = x_hat.detach().squeeze(1).numpy().astype(np.float64)
    batch_size = xr.shape[0]
    if batch_size != 4:
        raise ValueError(f"Expected batch size 4, got {batch_size}.")
    mse_mat = np.mean((xr[:, None, :] - xh[None, :, :]) ** 2, axis=-1)
    best_perm = min(PERMS_4, key=lambda perm: float(sum(mse_mat[i, perm[i]] for i in range(4))))

    mses = []
    rs = []
    for i in range(4):
        j = best_perm[i]
        mses.append(float(mse_mat[i, j]))
        if np.ptp(xr[i]) <= 0 or np.ptp(xh[j]) <= 0:
            rs.append(None)
        else:
            rs.append(float(np.clip(np.corrcoef(xr[i], xh[j])[0, 1], -1.0, 1.0)))
    return best_perm, mses, rs


def update_matching_loss(model, base_params, buffers, param_names, x_hat, y_logits, delta_obs, d_norm_sq, steps, lr, cos_weight):
    """Simulate unrolled local SGD steps from base_params and compare the resulting delta."""
    q = torch.softmax(y_logits, dim=-1)
    p_sim = {k: base_params[k].detach().requires_grad_(True) for k in param_names}
    for _ in range(steps):
        logits = functional_call(model, (p_sim, buffers), (x_hat,))
        loss = -(q * torch.log_softmax(logits, dim=-1)).sum(dim=-1).mean()
        grads = torch.autograd.grad(loss, [p_sim[k] for k in param_names], create_graph=True)
        p_sim = {k: p_sim[k] - lr * g for k, g in zip(param_names, grads)}

    delta_hat = torch.cat([(p_sim[k] - base_params[k]).reshape(-1) for k in param_names])
    rel_l2 = (delta_hat - delta_obs).pow(2).sum() / (d_norm_sq + 1e-12)
    cos_dist = 1.0 - nn.functional.cosine_similarity(delta_hat, delta_obs, dim=0)
    total = rel_l2 + cos_weight * cos_dist
    return total, rel_l2, cos_dist


def invert_batch_update(
    model,
    x_true,
    delta_obs,
    *,
    steps,
    lr,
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
    """Run multi-restart Adam + L-BFGS unrolled update inversion for a 4-window client batch."""
    model.eval()
    param_names = list(trainable(model).keys())
    all_param_names = [name for name, _ in model.named_parameters()]
    if param_names != all_param_names:
        raise ValueError("Expected all model parameters to be trainable for Experiment 2.")
    base_params = {k: v.detach().clone() for k, v in model.named_parameters()}
    buffers = {k: v.detach().clone() for k, v in model.named_buffers()}

    d_norm_sq = delta_obs.pow(2).sum()
    if not torch.isfinite(delta_obs).all() or float(d_norm_sq.sqrt().item()) <= 1e-12:
        return None, "zero_or_nonfinite_delta"

    best_result = None
    for restart in range(restarts):
        gen = torch.Generator().manual_seed(base_seed + restart)
        x_hat = (init_std * torch.randn(x_true.shape, generator=gen, dtype=x_true.dtype)).requires_grad_(True)
        y_logits = (init_std * torch.randn((x_true.shape[0], 2), generator=gen, dtype=x_true.dtype)).requires_grad_(True)

        optimizer = torch.optim.Adam([x_hat, y_logits], lr=adam_lr)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=adam_steps, eta_min=1e-4)

        trace = []
        best_restart_obj = float("inf")
        best_restart_x = x_hat.detach().clone()
        best_restart_y = y_logits.detach().clone()

        for step in range(adam_steps):
            optimizer.zero_grad()
            total, rel_l2, cos_dist = update_matching_loss(
                model, base_params, buffers, param_names, x_hat, y_logits, delta_obs, d_norm_sq, steps, lr, cos_weight
            )
            if step % log_every == 0 or step == adam_steps - 1:
                _, mses, rs = pair_batch_min_mse(x_true, x_hat)
                valid_rs = [r for r in rs if r is not None]
                trace.append({
                    "iteration": step,
                    "phase": "adam",
                    "objective": float(total.detach().item()),
                    "delta_rel_l2": float(rel_l2.detach().item()),
                    "delta_cosine_dist": float(cos_dist.detach().item()),
                    "batch_matched_mse": float(np.mean(mses)),
                    "batch_matched_pearson_r": float(np.mean(valid_rs)) if valid_rs else None,
                })
            obj_val = float(total.detach().item())
            if np.isfinite(obj_val) and obj_val < best_restart_obj:
                best_restart_obj = obj_val
                best_restart_x = x_hat.detach().clone()
                best_restart_y = y_logits.detach().clone()
            total.backward()
            optimizer.step()
            scheduler.step()

        with torch.no_grad():
            x_hat.copy_(best_restart_x)
            y_logits.copy_(best_restart_y)

        if lbfgs_steps > 0:
            lbfgs = torch.optim.LBFGS([x_hat, y_logits], lr=0.5, max_iter=lbfgs_max_iter, line_search_fn="strong_wolfe")
            for l_step in range(1, lbfgs_steps + 1):
                def closure():
                    lbfgs.zero_grad()
                    total, _, _ = update_matching_loss(
                        model, base_params, buffers, param_names, x_hat, y_logits, delta_obs, d_norm_sq, steps, lr, cos_weight
                    )
                    total.backward()
                    return total

                try:
                    lbfgs.step(closure)
                except RuntimeError:
                    break

                if not (torch.isfinite(x_hat).all() and torch.isfinite(y_logits).all()):
                    with torch.no_grad():
                        x_hat.copy_(best_restart_x)
                        y_logits.copy_(best_restart_y)
                    break

                total, rel_l2, cos_dist = update_matching_loss(
                    model, base_params, buffers, param_names, x_hat, y_logits, delta_obs, d_norm_sq, steps, lr, cos_weight
                )
                obj_val = float(total.detach().item())
                if np.isfinite(obj_val) and obj_val <= best_restart_obj:
                    best_restart_obj = obj_val
                    best_restart_x = x_hat.detach().clone()
                    best_restart_y = y_logits.detach().clone()
                else:
                    with torch.no_grad():
                        x_hat.copy_(best_restart_x)
                        y_logits.copy_(best_restart_y)

                _, mses, rs = pair_batch_min_mse(x_true, best_restart_x)
                valid_rs = [r for r in rs if r is not None]
                trace.append({
                    "iteration": adam_steps + l_step * lbfgs_max_iter,
                    "phase": "lbfgs",
                    "objective": best_restart_obj,
                    "delta_rel_l2": float(rel_l2.detach().item()),
                    "delta_cosine_dist": float(cos_dist.detach().item()),
                    "batch_matched_mse": float(np.mean(mses)),
                    "batch_matched_pearson_r": float(np.mean(valid_rs)) if valid_rs else None,
                })

        if best_result is None or best_restart_obj < best_result["objective"]:
            best_result = {
                "x_hat": best_restart_x,
                "y_logits": best_restart_y,
                "objective": best_restart_obj,
                "restart": restart,
                "trace": trace,
            }

    if best_result is None or not torch.isfinite(best_result["x_hat"]).all():
        return None, "nonfinite_reconstruction"
    return best_result, "ok"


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
    if case["model"] != "cnn" or case["mode"] != "full" or case["batch_size"] != 4:
        raise ValueError("Expected Experiment 2 full TinyCNN case with batch_size=4.")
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
    batch_rows = []
    convergence_rows = []

    for round_num in range(1, max_round + 1):
        selected = sample_clients(clients, participants, client_rng)

        if round_num in target_rounds:
            probe_rng = np.random.default_rng()
            probe_rng.bit_generator.state = data_rng.bit_generator.state
            round_batches = [
                [int(i) for i in probe_rng.choice(clients[c], case["batch_size"], replace=False)]
                for c in selected
            ]

            for pos, (client_id, batch_indices) in enumerate(zip(selected, round_batches)):
                batch_id = f"r{round_num:02d}-{client_id}"
                batch_sample_ids = []
                batch_patient_aliases = []
                for idx in batch_indices:
                    rec = str(record_ids[idx])
                    subj = "201" if rec == "202" else rec
                    alias = aliases[subj]
                    sid = f"r{round_num:02d}-{client_id}-{alias}-idx{idx:06d}"
                    batch_sample_ids.append(sid)
                    batch_patient_aliases.append(alias)
                    attempted_sample_ids.append(sid)

                x_true = windows[batch_indices]
                y_true = labels[batch_indices]
                delta_obs = extract_client_batch_update(
                    model, x_true, y_true, steps=case["local_steps"], lr=lr
                )
                delta_norm = float(delta_obs.norm().item())

                result, status = invert_batch_update(
                    model,
                    x_true,
                    delta_obs,
                    steps=case["local_steps"],
                    lr=lr,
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
                    x_hat = result["x_hat"]
                    inferred_slots = result["y_logits"].argmax(dim=-1).tolist()
                    perm, mses, rs = pair_batch_min_mse(x_true, x_hat)

                    x_true_np = x_true.squeeze(1).numpy().astype(np.float32)
                    x_hat_np = x_hat.squeeze(1).numpy().astype(np.float32)
                    for slot_i in range(4):
                        recon_slot = perm[slot_i]
                        sid = batch_sample_ids[slot_i]
                        pat = batch_patient_aliases[slot_i]
                        y_t = int(y_true[slot_i].item())
                        y_hat = int(inferred_slots[recon_slot])

                        references.append(x_true_np[slot_i])
                        comparisons.append(x_hat_np[recon_slot])
                        sample_ids.append(sid)
                        patient_ids.append(pat)
                        attempt_rows.append({
                            "sample_id": sid,
                            "batch_id": batch_id,
                            "round": round_num,
                            "client_id": client_id,
                            "batch_slot": slot_i,
                            "assigned_recon_slot": recon_slot,
                            "dataset_index": batch_indices[slot_i],
                            "patient_id": pat,
                            "true_label": y_t,
                            "inferred_label": y_hat,
                            "label_recovered": int(y_hat == y_t),
                            "delta_norm": delta_norm,
                            "final_objective": result["objective"],
                            "best_restart": result["restart"],
                            "status": status,
                            "mse": mses[slot_i],
                            "pearson_r": rs[slot_i],
                        })

                    valid_rs = [r for r in rs if r is not None]
                    batch_rows.append({
                        "batch_id": batch_id,
                        "round": round_num,
                        "client_id": client_id,
                        "delta_norm": delta_norm,
                        "final_objective": result["objective"],
                        "best_restart": result["restart"],
                        "status": status,
                        "true_pos_count": int(y_true.sum().item()),
                        "inferred_pos_count": int(sum(inferred_slots)),
                        "batch_mean_mse": float(np.mean(mses)),
                        "batch_mean_pearson_r": float(np.mean(valid_rs)) if valid_rs else None,
                        "pairing_permutation": ",".join(str(p) for p in perm),
                    })
                    for row in result["trace"]:
                        convergence_rows.append({
                            "batch_id": batch_id,
                            "round": round_num,
                            "client_id": client_id,
                            **row,
                        })
                    r_mean = float(np.mean(valid_rs)) if valid_rs else float("nan")
                    print(
                        f"[{args.case}] {batch_id} ({','.join(batch_patient_aliases[:1])}.. B=4,K={case['local_steps']}) "
                        f"obj={result['objective']:.4f} mean_mse={np.mean(mses):.4f} mean_r={r_mean:.4f}",
                        flush=True,
                    )
                else:
                    batch_rows.append({
                        "batch_id": batch_id,
                        "round": round_num,
                        "client_id": client_id,
                        "delta_norm": delta_norm,
                        "final_objective": None,
                        "best_restart": None,
                        "status": status,
                        "true_pos_count": int(y_true.sum().item()),
                        "inferred_pos_count": None,
                        "batch_mean_mse": None,
                        "batch_mean_pearson_r": None,
                        "pairing_permutation": None,
                    })
                    for slot_i in range(4):
                        attempt_rows.append({
                            "sample_id": batch_sample_ids[slot_i],
                            "batch_id": batch_id,
                            "round": round_num,
                            "client_id": client_id,
                            "batch_slot": slot_i,
                            "assigned_recon_slot": None,
                            "dataset_index": batch_indices[slot_i],
                            "patient_id": batch_patient_aliases[slot_i],
                            "true_label": int(y_true[slot_i].item()),
                            "inferred_label": None,
                            "label_recovered": 0,
                            "delta_norm": delta_norm,
                            "final_objective": None,
                            "best_restart": None,
                            "status": status,
                            "mse": None,
                            "pearson_r": None,
                        })
                    print(f"[{args.case}] {batch_id} FAILED ({status})", flush=True)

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
    ok_batches = [b for b in batch_rows if b["status"] == "ok"]
    mse_vals = np.asarray([r["mse"] for r in ok_rows], dtype=np.float64)
    r_vals = np.asarray([r["pearson_r"] for r in ok_rows if r["pearson_r"] is not None], dtype=np.float64)
    median_mse = float(np.median(mse_vals)) if len(mse_vals) else None
    nearest_row = min(ok_rows, key=lambda r: abs(r["mse"] - median_mse)) if ok_rows and median_mse is not None else None

    config = {
        "case_id": args.case,
        **case,
        "seed": args.seed,
        "target_rounds": target_rounds,
        "learning_rate": lr,
        "setup_directory": str(setup),
        "partitions_sha256": manifest_hash,
        "initial_checkpoint": starting_checkpoint,
        "signal_units": "standardized_mlii_zscore",
        "normalization": manifest["normalization"],
        "label_assumption": "Joint soft-label DLG optimization (y_logits optimized jointly with x_hat); true batch labels not supplied to attacker.",
        "batch_pairing_method": "Exact minimum-MSE one-to-one bipartite assignment across all 4! = 24 permutations within each 4-window client batch.",
        "attack_method": f"Unrolled {case['local_steps']}-step SGD update matching (normalized L2 + {args.cos_weight} * cosine distance) with Adam + L-BFGS polish",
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
        "attempted_batches": len(batch_rows),
        "valid_batches": len(ok_batches),
        "attempted_pairs": len(attempted_sample_ids),
        "valid_pairs": len(ok_rows),
        "failed_pairs": len(attempted_sample_ids) - len(ok_rows),
        "missing_pairs": 0,
        "patients": len(set(patient_ids)),
        "paired_label_recovery_correct": sum(r["label_recovered"] for r in ok_rows),
        "paired_label_recovery_total": len(ok_rows),
        "batch_pos_count_exact": sum(1 for b in ok_batches if b["true_pos_count"] == b["inferred_pos_count"]),
        "batch_pos_count_total": len(ok_batches),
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
        "nearest_median_mse_sample_id": nearest_row["sample_id"] if nearest_row else None,
        "nearest_median_mse_batch_id": nearest_row["batch_id"] if nearest_row else None,
    }
    save_json(output / "config.json", config)
    save_json(output / "summary.json", summary)
    save_csv(output / "attempts.csv", attempt_rows)
    save_csv(output / "batches.csv", batch_rows)
    if convergence_rows:
        save_csv(output / "convergence.csv", convergence_rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--setup-dir", type=Path, default=Path("outputs/runs/setup/mitdb-v1-seed2026-cnn"))
    parser.add_argument("--aliases-path", type=Path, default=Path("outputs/local-metadata/mitdb-patient-aliases.json"))
    parser.add_argument("--case", choices=("E2-A", "E2-B"), required=True)
    parser.add_argument("--rounds", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--restarts", type=int, default=3)
    parser.add_argument("--adam-steps", type=int, default=600)
    parser.add_argument("--adam-lr", type=float, default=0.05)
    parser.add_argument("--lbfgs-steps", type=int, default=3)
    parser.add_argument("--lbfgs-max-iter", type=int, default=30)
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
    print(f"Saved {args.case} batch reconstructions to {args.output_dir}")


if __name__ == "__main__":
    main()
