# Running experiments and viewing results

Run commands from the project root. Codex runs setup, training, evaluation, and plotting and saves the artifacts for review. Use the links to inspect results and the commands to reproduce them when needed.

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

### Waveform evaluation

The waveform scorer evaluates supplied, already paired outputs. It accepts an NPZ with aligned `reference` and `comparison` arrays of shape `(N, 512)`, plus Unicode string arrays `sample_ids` and `patient_ids` of length `N`. Use the reporting pseudonyms in `patient_ids`. Score each case separately and set `E1_CASE` to `E1-A` or `E1-B`. Use the bundle path, units, and documented source in the command below. Use `--plot-sample` with an ID from the bundle to save an overlay. Use a fresh output directory for each rerun.

```bash
.venv-ecg/bin/python score_waveforms.py \
  --input "$PAIRED_WAVEFORMS" --source "$EVIDENCE_SOURCE" --units "$SIGNAL_UNITS" \
  --output-dir "outputs/runs/experiment-1/${E1_CASE}-waveform-scores"
```

The scorer saves per-pair MSE and Pearson correlation, aggregate metrics, and the number of undefined correlations. Review `metrics.csv` for per-pair values, `metrics.json` for the summary, and `figures/waveform-overlay.png` for the optional figure. Keep the supplied attempt list and convergence history with their provenance so missing outputs and convergence plots can be reported accurately. [Experiment 1 plan](REPORT.md#experiment-1)

## Experiment 2

Use `--case E2-A` (batch size 4, one step) and `--case E2-B` (batch size 4, five steps) with the shared E1-B baseline. Save matched-run settings with the results. Review per-pair metrics in CSV and compare MSE and Pearson correlation by setting when compatible waveform outputs are available.

## Experiment 3

Use `--case E3-A` for adapter and head and `--case E3-B` for head only. Use the matching E1-B baseline. To collect memory on all three settings, add `--measure-client-memory`. It measures peak resident set size in bytes for a fresh worker running one client batch. The value includes Python and PyTorch runtime memory, so compare it on the same host with the same thread count. Review validation curves and the table of trainable parameters, payload bytes, and memory. Add waveform metrics when compatible outputs are available.
