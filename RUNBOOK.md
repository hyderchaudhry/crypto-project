# Running experiments and viewing results

Run commands from the project root. Execution includes runs setup, training, evaluation, and plotting and saves the artifacts for review. Use the links to inspect results and the commands to reproduce them when needed.

## Setup

The existing `.venv-ecg` uses Anaconda Python 3.13 on this machine. The Python dependencies are listed in [requirements.txt](requirements.txt). The raw dataset lives under `data/raw/mitdb/`.

The shared setup run ID is `mitdb-v1-seed2026-cnn`. Open the [pretraining figure](outputs/runs/setup/mitdb-v1-seed2026-cnn/figures/pretraining.png), [epoch metrics](outputs/runs/setup/mitdb-v1-seed2026-cnn/metrics.csv), [class counts by split and client](outputs/runs/setup/mitdb-v1-seed2026-cnn/class-counts.csv), or [setup checks](outputs/runs/setup/mitdb-v1-seed2026-cnn/metrics.json). Open CSV files in a spreadsheet to sort or compare results.

To regenerate the ECG preview and shared setup, use a fresh output directory for each command.

```bash
mkdir -p outputs/.matplotlib
MPLCONFIGDIR="$PWD/outputs/.matplotlib" .venv-ecg/bin/python ecg_preview.py \
  --record 100 --lead MLII --symbol N \
  --output-dir outputs/runs/setup/mitdb-100-mlii-normal-rerun
.venv-ecg/bin/python prepare_setup.py \
  --seed 2026 --epochs 8 --batch-size 128 --threads 4 \
  --output-dir outputs/runs/setup/mitdb-v1-seed2026-cnn-rerun
```

The setup command writes normalized windows and labels to `dataset.npz`, the split and client manifest to `partitions.json`, and the selected weights to `checkpoints/shared-cnn.pt`. It also saves the effective configuration, validation metrics, and a pretraining plot. For a quicker infrastructure check, use `--epochs 1` with its own run ID.

For reporting, use the [pseudonymous ECG preview](outputs/runs/setup/patient-aliases/figures/ecg-preview.png), [512-row preview CSV](outputs/runs/setup/patient-aliases/preview.csv), and [cohort table](outputs/runs/setup/patient-aliases/cohort.csv). Plot `amplitude_mv` against `seconds_from_annotation` to recreate the curve in a spreadsheet. The row with `is_annotation=1` marks time zero. Keep the alias mapping in local metadata when sharing the reporting files.

### Shared training command

Use the saved setup directory and set `--case` to one of the configurations below. The default run uses 30 rounds, 10 clients per round, and the full validation split. This example is a one-round check with 256 validation windows. Use a new output path for each run. For the full run, omit `--rounds 1` and `--validation-limit 256` and put the output under the corresponding experiment group.

```bash
.venv-ecg/bin/python run_federated.py \
  --setup-dir outputs/runs/setup/mitdb-v1-seed2026-cnn \
  --case E1-B --rounds 1 --validation-limit 256 \
  --output-dir outputs/runs/setup/e1-b-runner-check
```

The command saves the round schedule in `rounds.json`, utility per round in `metrics.csv`, final metrics and payload size in `metrics.json`, the final model under `checkpoints/`, and validation curves under `figures/`. Use `--evaluate-test` for final held-out scoring after the experiment protocol is fixed. Match the seed across comparison runs to match client selection and, for equal batch sizes, the sampled windows.

### Saving runs

Save every results-producing run under a fresh `outputs/runs/<group>/<run-id>/`. Use `setup`, `experiment-1`, `experiment-2`, or `experiment-3` for the group. Keep effective settings in `config.json`, summaries in `metrics.json`, tabular results in CSV, and plots under `figures/`. Record the dataset and split version, seed, shared checkpoint, and sample IDs where relevant. Git ignores `outputs/`. Archive a run directory separately to share or retain its artifacts.

## Experiment 1

### Training and utility

Open the [MLP validation curve](outputs/runs/experiment-1/E1-A-seed2026/figures/validation.png) or the [CNN validation curve](outputs/runs/experiment-1/E1-B-seed2026/figures/validation.png). For per-round values, open the [MLP CSV](outputs/runs/experiment-1/E1-A-seed2026/metrics.csv) or the [CNN CSV](outputs/runs/experiment-1/E1-B-seed2026/metrics.csv). Each run also stores final validation and held-out test metrics in `metrics.json`.

Reproduce the completed 30-round training runs with a fresh output directory for each case. The CNN command includes the client memory probe for the shared baseline.

```bash
.venv-ecg/bin/python run_federated.py \
  --setup-dir outputs/runs/setup/mitdb-v1-seed2026-cnn \
  --case E1-A --seed 2026 --evaluate-test \
  --output-dir outputs/runs/experiment-1/E1-A-seed2026-rerun
.venv-ecg/bin/python run_federated.py \
  --setup-dir outputs/runs/setup/mitdb-v1-seed2026-cnn \
  --case E1-B --seed 2026 --evaluate-test --measure-client-memory \
  --output-dir outputs/runs/experiment-1/E1-B-seed2026-rerun
```

### Waveform reconstruction and evaluation

The completed proof of concept has 30 matched pairs from 21 patients in rounds 1–3. The artifact audit recomputed MSE and Pearson correlation from the saved waveforms and checked the relative comparisons against the per-window score CSVs. Use the comparison summary for results, the matched overlays for waveform fidelity, and the convergence plot for recorded iteration history. The CNN's near-zero median correlation applies to this specific panel and protocol. [Audit scope and limitations](REPORT.md#experiment-1)

[reconstruct_waveforms.py](reconstruct_waveforms.py) replays the deterministic federated schedule (`seed 2026`), extracts each single-client parameter delta `Δθ = θ_local − θ_global` at the start of Rounds 1–3 (30 matched windows across 21 pseudonymous patients), infers the label analytically via iDLG from the head bias update, and runs multi-restart Adam + L-BFGS gradient matching to produce separate `paired_waveforms.npz` bundles and convergence traces. [score_waveforms.py](score_waveforms.py) scores each bundle, and [summarize_experiment1.py](summarize_experiment1.py) verifies cross-case compatibility and plots the reconstruction convergence curves, matched representative overlays (nearest median MSE per case), and metric distributions.

Open the scored outputs and figures:

- [E1-A scored metrics](outputs/runs/experiment-1/E1-A-waveform-scores/metrics.json) · [E1-A per-pair CSV](outputs/runs/experiment-1/E1-A-waveform-scores/metrics.csv) · [E1-A representative overlay](outputs/runs/experiment-1/E1-A-waveform-scores/figures/waveform-overlay.png)
- [E1-B scored metrics](outputs/runs/experiment-1/E1-B-waveform-scores/metrics.json) · [E1-B per-pair CSV](outputs/runs/experiment-1/E1-B-waveform-scores/metrics.csv) · [E1-B representative overlay](outputs/runs/experiment-1/E1-B-waveform-scores/figures/waveform-overlay.png)
- [Matched comparison summary](outputs/runs/experiment-1/E1-comparison-summary/comparison_summary.json) · [Matched pairs CSV](outputs/runs/experiment-1/E1-comparison-summary/matched_pairs.csv) · [Matched overlays](outputs/runs/experiment-1/E1-comparison-summary/figures/matched-overlays.png) · [Reconstruction convergence](outputs/runs/experiment-1/E1-comparison-summary/figures/reconstruction-convergence.png) · [Metric distributions](outputs/runs/experiment-1/E1-comparison-summary/figures/metric-distributions.png)

To rerun reconstruction, scoring, and comparison plotting in fresh output directories:

```bash
.venv-ecg/bin/python reconstruct_waveforms.py \
  --case E1-A --rounds 1 2 3 \
  --output-dir outputs/runs/experiment-1/E1-A-reconstructions-r1to3-rerun
.venv-ecg/bin/python reconstruct_waveforms.py \
  --case E1-B --rounds 1 2 3 \
  --output-dir outputs/runs/experiment-1/E1-B-reconstructions-r1to3-rerun
.venv-ecg/bin/python score_waveforms.py \
  --input outputs/runs/experiment-1/E1-A-reconstructions-r1to3-rerun/paired_waveforms.npz \
  --units standardized_mlii_zscore \
  --source "E1-A gradient inversion (Rounds 1-3, seed 2026)" \
  --plot-sample r01-client-10-P044-idx065649 \
  --output-dir outputs/runs/experiment-1/E1-A-waveform-scores-rerun
.venv-ecg/bin/python score_waveforms.py \
  --input outputs/runs/experiment-1/E1-B-reconstructions-r1to3-rerun/paired_waveforms.npz \
  --units standardized_mlii_zscore \
  --source "E1-B gradient inversion (Rounds 1-3, seed 2026)" \
  --plot-sample r02-client-13-P041-idx053942 \
  --output-dir outputs/runs/experiment-1/E1-B-waveform-scores-rerun
.venv-ecg/bin/python summarize_experiment1.py \
  --e1a-recon-dir outputs/runs/experiment-1/E1-A-reconstructions-r1to3-rerun \
  --e1b-recon-dir outputs/runs/experiment-1/E1-B-reconstructions-r1to3-rerun \
  --e1a-score-dir outputs/runs/experiment-1/E1-A-waveform-scores-rerun \
  --e1b-score-dir outputs/runs/experiment-1/E1-B-waveform-scores-rerun \
  --output-dir outputs/runs/experiment-1/E1-comparison-summary-rerun
```

## Experiment 2

The full utility runs are saved under `outputs/runs/experiment-2/E2-A-seed2026/` and `outputs/runs/experiment-2/E2-B-seed2026/`. The comparison reuses `outputs/runs/experiment-1/E1-B-seed2026/`. Open the [comparison figure](outputs/runs/experiment-2/utility-comparison-seed2026/figures/utility-comparison.png), [CSV](outputs/runs/experiment-2/utility-comparison-seed2026/utility.csv), [E2-A per-round scores](outputs/runs/experiment-2/E2-A-seed2026/metrics.csv), or [E2-B per-round scores](outputs/runs/experiment-2/E2-B-seed2026/metrics.csv).

For reproduction, choose fresh output directories. These commands reproduce the two full training runs and rebuild the comparison figure from their saved classifier metrics.

```bash
.venv-ecg/bin/python run_federated.py \
  --setup-dir outputs/runs/setup/mitdb-v1-seed2026-cnn \
  --case E2-A --seed 2026 --evaluate-test \
  --output-dir outputs/runs/experiment-2/E2-A-seed2026-rerun
.venv-ecg/bin/python run_federated.py \
  --setup-dir outputs/runs/setup/mitdb-v1-seed2026-cnn \
  --case E2-B --seed 2026 --evaluate-test \
  --output-dir outputs/runs/experiment-2/E2-B-seed2026-rerun
.venv-ecg/bin/python summarize_experiment2.py \
  --e1b outputs/runs/experiment-1/E1-B-seed2026 \
  --e2a outputs/runs/experiment-2/E2-A-seed2026-rerun \
  --e2b outputs/runs/experiment-2/E2-B-seed2026-rerun \
  --output-dir outputs/runs/experiment-2/utility-comparison-seed2026-rerun
```

### Waveform reconstruction and privacy evaluation

The saved E2-A and E2-B results share 120 reference windows from 24 patients and 30 client batches in rounds 1–3. The audit recomputed waveform and label metrics and checked the saved convergence logs. The E2 convergence curves summarize 30 batch histories per case, covering 120 windows. Use the E1-B curves as a descriptive reference because the sample panel and evaluation protocol differ. [Audit and interpretation](REPORT.md#experiment-2)

[reconstruct_experiment2.py](reconstruct_experiment2.py) replays Rounds 1–3 (`seed 2026`, 30 batches × 4 windows = `120` windows across `24` patients), simulates each client's 1-step (`E2-A`) or 5-step (`E2-B`) local SGD delta, runs unrolled multi-step update inversion with joint soft-label optimization (`y_logits`), and pairs each reconstructed slot to its reference via exact 24-permutation minimum-MSE bipartite matching. [score_waveforms.py](score_waveforms.py) scores each bundle, and [summarize_experiment2_privacy.py](summarize_experiment2_privacy.py) verifies compatibility and generates the convergence, matched-overlay, and distribution plots.

Open the scored outputs and figures:

- [E2-A scored metrics](outputs/runs/experiment-2/E2-A-waveform-scores/metrics.json) · [E2-A per-pair CSV](outputs/runs/experiment-2/E2-A-waveform-scores/metrics.csv) · [E2-A representative overlay](outputs/runs/experiment-2/E2-A-waveform-scores/figures/waveform-overlay.png)
- [E2-B scored metrics](outputs/runs/experiment-2/E2-B-waveform-scores/metrics.json) · [E2-B per-pair CSV](outputs/runs/experiment-2/E2-B-waveform-scores/metrics.csv) · [E2-B representative overlay](outputs/runs/experiment-2/E2-B-waveform-scores/figures/waveform-overlay.png)
- [Privacy comparison summary](outputs/runs/experiment-2/E2-privacy-comparison/comparison_summary.json) · [Matched E2 pairs CSV](outputs/runs/experiment-2/E2-privacy-comparison/matched_e2_pairs.csv) · [Matched overlays](outputs/runs/experiment-2/E2-privacy-comparison/figures/matched-overlays.png) · [Reconstruction convergence](outputs/runs/experiment-2/E2-privacy-comparison/figures/reconstruction-convergence.png) · [Metric distributions](outputs/runs/experiment-2/E2-privacy-comparison/figures/metric-distributions.png)

To rerun Experiment 2 reconstruction, scoring, and privacy plotting in fresh output directories:

```bash
.venv-ecg/bin/python reconstruct_experiment2.py \
  --case E2-A --rounds 1 2 3 \
  --output-dir outputs/runs/experiment-2/E2-A-reconstructions-r1to3-rerun
.venv-ecg/bin/python reconstruct_experiment2.py \
  --case E2-B --rounds 1 2 3 \
  --output-dir outputs/runs/experiment-2/E2-B-reconstructions-r1to3-rerun
.venv-ecg/bin/python score_waveforms.py \
  --input outputs/runs/experiment-2/E2-A-reconstructions-r1to3-rerun/paired_waveforms.npz \
  --units standardized_mlii_zscore \
  --source "E2-A unrolled update inversion (batch=4, steps=1, Rounds 1-3, seed 2026)" \
  --plot-sample r02-client-04-P012-idx099670 \
  --output-dir outputs/runs/experiment-2/E2-A-waveform-scores-rerun
.venv-ecg/bin/python score_waveforms.py \
  --input outputs/runs/experiment-2/E2-B-reconstructions-r1to3-rerun/paired_waveforms.npz \
  --units standardized_mlii_zscore \
  --source "E2-B unrolled update inversion (batch=4, steps=5, Rounds 1-3, seed 2026)" \
  --plot-sample r03-client-17-P039-idx079922 \
  --output-dir outputs/runs/experiment-2/E2-B-waveform-scores-rerun
.venv-ecg/bin/python summarize_experiment2_privacy.py \
  --e1b-recon-dir outputs/runs/experiment-1/E1-B-reconstructions-r1to3 \
  --e1b-score-dir outputs/runs/experiment-1/E1-B-waveform-scores \
  --e2a-recon-dir outputs/runs/experiment-2/E2-A-reconstructions-r1to3-rerun \
  --e2b-recon-dir outputs/runs/experiment-2/E2-B-reconstructions-r1to3-rerun \
  --e2a-score-dir outputs/runs/experiment-2/E2-A-waveform-scores-rerun \
  --e2b-score-dir outputs/runs/experiment-2/E2-B-waveform-scores-rerun \
  --utility-csv outputs/runs/experiment-2/utility-comparison-seed2026/utility.csv \
  --output-dir outputs/runs/experiment-2/E2-privacy-comparison-rerun
```

## Experiment 3

The full runs are saved under `outputs/runs/experiment-3/E3-A-seed2026/` and `outputs/runs/experiment-3/E3-B-seed2026/`. They reuse the E1-B baseline. Open the [comparison figure](outputs/runs/experiment-3/utility-resource-comparison-seed2026/figures/utility-resource.png), [comparison CSV](outputs/runs/experiment-3/utility-resource-comparison-seed2026/utility-resource.csv), [adapter validation curve](outputs/runs/experiment-3/E3-A-seed2026/figures/validation.png), or [head-only validation curve](outputs/runs/experiment-3/E3-B-seed2026/figures/validation.png).

Reproduce both 30-round runs and their comparison with new output IDs. The memory flag records peak RSS in bytes for a fresh worker running one client batch. Compare these measurements on the same host with the same number of threads.

```bash
.venv-ecg/bin/python run_federated.py \
  --setup-dir outputs/runs/setup/mitdb-v1-seed2026-cnn \
  --case E3-A --seed 2026 --evaluate-test --measure-client-memory \
  --output-dir outputs/runs/experiment-3/E3-A-seed2026-rerun
.venv-ecg/bin/python run_federated.py \
  --setup-dir outputs/runs/setup/mitdb-v1-seed2026-cnn \
  --case E3-B --seed 2026 --evaluate-test --measure-client-memory \
  --output-dir outputs/runs/experiment-3/E3-B-seed2026-rerun
.venv-ecg/bin/python summarize_experiment3.py \
  --e1b outputs/runs/experiment-1/E1-B-seed2026 \
  --e3a outputs/runs/experiment-3/E3-A-seed2026-rerun \
  --e3b outputs/runs/experiment-3/E3-B-seed2026-rerun \
  --output-dir outputs/runs/experiment-3/utility-resource-comparison-seed2026-rerun
```

### Waveform reconstruction and privacy evaluation

The saved privacy comparison contains the same 30 reference windows from 21 patients for E1-B, E3-A, and E3-B. The artifact audit recomputed MSE and Pearson correlation and checked reference alignment, label counts, and convergence logs. Use the utility and resource figure for the communication comparison, and the matched overlays and distribution plot for waveform fidelity. [Audit scope and interpretation](REPORT.md#experiment-3)

[reconstruct_experiment3.py](reconstruct_experiment3.py) replays the exact Rounds 1–3 client schedule (`seed 2026`, `30` matched windows across `21` patients, identical to E1-B), extracts `head.bias` by parameter name for analytical iDLG label recovery, and runs multi-restart Adam + L-BFGS gradient matching over each mode's trainable parameters (`adapter + head` for E3-A, `head` only for E3-B). [score_waveforms.py](score_waveforms.py) scores each bundle, and [summarize_experiment3_privacy.py](summarize_experiment3_privacy.py) verifies 3-way bundle compatibility (`E1-B`, `E3-A`, `E3-B`) and plots the convergence, matched-overlay, and distribution figures.

Open the scored outputs and figures:

- [E3-A scored metrics](outputs/runs/experiment-3/E3-A-waveform-scores/metrics.json) · [E3-A per-pair CSV](outputs/runs/experiment-3/E3-A-waveform-scores/metrics.csv) · [E3-A representative overlay](outputs/runs/experiment-3/E3-A-waveform-scores/figures/waveform-overlay.png)
- [E3-B scored metrics](outputs/runs/experiment-3/E3-B-waveform-scores/metrics.json) · [E3-B per-pair CSV](outputs/runs/experiment-3/E3-B-waveform-scores/metrics.csv) · [E3-B representative overlay](outputs/runs/experiment-3/E3-B-waveform-scores/figures/waveform-overlay.png)
- [Privacy comparison summary](outputs/runs/experiment-3/E3-privacy-comparison/comparison_summary.json) · [Matched E3 pairs CSV](outputs/runs/experiment-3/E3-privacy-comparison/matched_e3_pairs.csv) · [Matched overlays](outputs/runs/experiment-3/E3-privacy-comparison/figures/matched-overlays.png) · [Reconstruction convergence](outputs/runs/experiment-3/E3-privacy-comparison/figures/reconstruction-convergence.png) · [Metric distributions](outputs/runs/experiment-3/E3-privacy-comparison/figures/metric-distributions.png)

To rerun Experiment 3 reconstruction, scoring, and privacy plotting in fresh output directories:

```bash
.venv-ecg/bin/python reconstruct_experiment3.py \
  --case E3-A --rounds 1 2 3 \
  --output-dir outputs/runs/experiment-3/E3-A-reconstructions-r1to3-rerun
.venv-ecg/bin/python reconstruct_experiment3.py \
  --case E3-B --rounds 1 2 3 \
  --output-dir outputs/runs/experiment-3/E3-B-reconstructions-r1to3-rerun
.venv-ecg/bin/python score_waveforms.py \
  --input outputs/runs/experiment-3/E3-A-reconstructions-r1to3-rerun/paired_waveforms.npz \
  --units standardized_mlii_zscore \
  --source "E3-A gradient inversion (adapter + head, Rounds 1-3, seed 2026)" \
  --plot-sample r03-client-07-P026-idx038417 \
  --output-dir outputs/runs/experiment-3/E3-A-waveform-scores-rerun
.venv-ecg/bin/python score_waveforms.py \
  --input outputs/runs/experiment-3/E3-B-reconstructions-r1to3-rerun/paired_waveforms.npz \
  --units standardized_mlii_zscore \
  --source "E3-B gradient inversion (head only, Rounds 1-3, seed 2026)" \
  --plot-sample r01-client-12-P017-idx007874 \
  --output-dir outputs/runs/experiment-3/E3-B-waveform-scores-rerun
.venv-ecg/bin/python summarize_experiment3_privacy.py \
  --e1b-recon-dir outputs/runs/experiment-1/E1-B-reconstructions-r1to3 \
  --e1b-score-dir outputs/runs/experiment-1/E1-B-waveform-scores \
  --e3a-recon-dir outputs/runs/experiment-3/E3-A-reconstructions-r1to3-rerun \
  --e3b-recon-dir outputs/runs/experiment-3/E3-B-reconstructions-r1to3-rerun \
  --e3a-score-dir outputs/runs/experiment-3/E3-A-waveform-scores-rerun \
  --e3b-score-dir outputs/runs/experiment-3/E3-B-waveform-scores-rerun \
  --utility-resource-csv outputs/runs/experiment-3/utility-resource-comparison-seed2026/utility-resource.csv \
  --output-dir outputs/runs/experiment-3/E3-privacy-comparison-rerun
```
