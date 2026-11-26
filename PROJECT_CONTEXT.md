# Federated ECG privacy study · Project context and handoff

**Last verified 26 November 2026.** Start here when continuing the project in a new chat, agent, or workspace. [STATUS.md](STATUS.md) tracks progress, [RUNBOOK.md](RUNBOOK.md) contains commands and viewing options, and [REPORT.md](REPORT.md) contains the cumulative methodology and verified results.

## What we are building

This is a strictly academic, software-only course project on ECG classification and federated learning. Twenty logical IoT clients hold separate training data and take part in a synchronous federation. An honest-but-curious server follows training and aggregation but is modeled as having visibility into individual client updates. The study asks whether changes that make local training cheaper also change how much a client update can reveal about the input.

> How does resource-efficient local training on federated IoT devices affect the ability of an honest-but-curious central server to reconstruct private ECG signals from client updates?

The project is an empirical comparison with three experiments. Experiment 1 is a single-example proof of concept. Experiment 2 changes the batch size and number of local steps in a controlled comparison. Experiment 3 is the main experiment and changes which parameters the client trains. Scope is limited to one ECG dataset, simulated clients, SGD, and one TinyCNN backbone, with an MLP for the initial proof of concept. Cryptographic defenses, hardware, energy estimation, and network simulation are outside the study scope.

Last year's KeySiphon report was a reference for organizing evidence around a setup diagram, representative traces, and results tables. It was a hardware project. This repository is organized for running the software study under **Setup**, **Experiment 1**, **Experiment 2**, and **Experiment 3**. The formal report can be assembled separately when the experiments are ready.

## Setup · Complete and verified

| Setting | Fixed value |
| --- | --- |
| Data | Public MIT-BIH Arrhythmia Database v1.0.0 |
| Input | MLII, 360 Hz, one beat-centered window of shape `1 × 512` |
| Classification | Binary normal versus selected non-normal beats |
| Environment | Python 3.13, PyTorch, WFDB, NumPy, Matplotlib, and CPU-only training |
| Federation | 20 logical clients, 10 distinct participants per round, 30 rounds |
| Default seed | `2026` |
| Optimization | Plain SGD at `0.01`, cross-entropy loss |
| Model check | MLP with 64 hidden units and a two-logit output for E1-A |
| Main model | Tiny 1D CNN with convolution widths 8, 16, and 32, global max pooling, and a two-class head |

The local download passed all 704 published checksums. Records `102` and `104` lack MLII and were excluded. Records `201` and `202` represent the same subject and were grouped together. A window contains 256 samples before its annotation and 256 samples starting at it. Class 0 is annotation `N`. Class 1 comprises `L, R, A, a, J, S, V, E, F, e, j`. The scalar mean and standard deviation are fitted on training windows and applied to every split. Reporting uses patient aliases `P001`–`P045`; source record IDs remain in the local reproducibility metadata. Alias labels are pseudonyms, and waveforms remain linkable to the public source. [PhysioNet dataset](https://physionet.org/content/mitdb/1.0.0/) · [Academic-use notice](README-ACADEMIC.md)

| Split | Subjects | Windows | Class 0 | Class 1 |
| --- | ---: | ---: | ---: | ---: |
| Train | 26 | 55,669 | 45,576 | 10,093 |
| Validation | 9 | 22,170 | 17,055 | 5,115 |
| Test | 10 | 23,265 | 12,097 | 11,168 |
| Total | 45 | 101,104 | 74,728 | 26,376 |

The training subjects were assigned to 20 clients by subject. Each chosen client starts a round from the current global model. The server averages local trainable-parameter deltas weighted by batch size. Client selection and local sample selection use separate seeded random streams. Multi-step clients reuse the selected local batch. One-round smoke tests passed for all six configurations. The one-step and five-step aggregations were verified against independently trained local models.

The canonical setup run is `outputs/runs/setup/mitdb-v1-seed2026-cnn/`. Its shared CNN checkpoint was selected by validation macro-F1 after eight centralized CPU epochs with batch size 128 and inverse-class-frequency sampling on the training split. It attained 86.60% accuracy and 0.7839 macro-F1 on validation. Use this checkpoint for all CNN comparisons. Replaying an earlier setup run can introduce a different model or checkpoint. [Setup configuration](outputs/runs/setup/mitdb-v1-seed2026-cnn/config.json) · [Saved split](outputs/runs/setup/mitdb-v1-seed2026-cnn/partitions.json) · [Pretraining curves](outputs/runs/setup/mitdb-v1-seed2026-cnn/figures/pretraining.png)

## Experiment matrix

| ID | Model and initialization | Batch | Steps | Trainable component | Recorded state |
| --- | --- | ---: | ---: | --- | --- |
| E1-A | MLP, seeded random | 1 | 1 | Full | 30-round training and utility complete |
| E1-B | TinyCNN, shared checkpoint | 1 | 1 | Full | 30-round training and utility complete |
| E2-A | TinyCNN, shared checkpoint | 4 | 1 | Full | One-round setup check passed |
| E2-B | TinyCNN, shared checkpoint | 4 | 5 | Full | One-round setup check passed |
| E3-A | TinyCNN, shared checkpoint | 1 | 1 | Adapter and head | One-round setup check passed |
| E3-B | TinyCNN, shared checkpoint | 1 | 1 | Head only | One-round setup check passed |

E1-B is the shared **training baseline**. Treat it as a baseline for reconstruction comparisons only when the supplied waveform evidence matches the conditions being compared. The single-step SGD setting is used for both E1 cases, E2-A, and both adaptation modes. E2-B uses a multi-step local parameter update.

## Experiment 1 · Training complete, reconstruction evaluation pending

The question is whether the single-example setting yields a recognizable ECG reconstruction. The completed runs used identical client schedules, batch size 1, one local SGD step, seed `2026`, and all 30 rounds. The final checkpoints were independently reloaded to reproduce their metrics on 22,170 validation windows and 23,265 held-out test windows.

| Configuration | Round-30 validation accuracy | Validation macro-F1 | Held-out test accuracy | Test macro-F1 |
| --- | ---: | ---: | ---: | ---: |
| E1-A · MLP | 77.52% | 0.4634 | 54.15% | 0.4002 |
| E1-B · CNN | 79.64% | 0.5522 | 64.57% | 0.6274 |

The CNN started at validation macro-F1 0.7839 and finished at 0.5522. Utility was measured at round 30. The different initializations and pretraining histories limit any architecture-only interpretation. These results describe classification utility. The question about ECG reconstruction remains open. [E1-A metrics](outputs/runs/experiment-1/E1-A-seed2026/metrics.json) · [E1-B metrics](outputs/runs/experiment-1/E1-B-seed2026/metrics.json) · [Experiment 1 plan](REPORT.md#experiment-1)

> **Step Codex can’t perform.** Implementing or running gradient inversion to generate ECG reconstructions from client updates. Reconstruction evaluation can proceed once completed waveform outputs are supplied.

For post-hoc evaluation, use separate bundles for each case. `score_waveforms.py` accepts paired arrays `reference` and `comparison` shaped `(N, 512)`, with `sample_ids` and pseudonymous `patient_ids`. Confirm correspondence, aligned time axes and amplitude units, case provenance, and checkpoint or round before scoring. Cover multiple subjects and report the actual number of patients and windows. A matched sample panel supports direct comparison. Save per-window MSE and Pearson correlation, counts of undefined correlations and missing pairs, representative overlays, and convergence curves when compatible logs are supplied. Distinguish classifier validation curves from reconstruction convergence curves. [Waveform evaluation format and commands](RUNBOOK.md#experiment-1)

## Experiment 2 · Full runs pending

Compare **E1-B versus E2-A** for the batch-size change, then **E2-A versus E2-B** for the local-step change. For E2-A and E2-B, use the same starting checkpoint, seed, client schedule, and four sampled windows per client. The five-step client repeats that batch. Persist the exact settings and report validation and held-out utility alongside reconstruction results when compatible waveform pairs are supplied. Reuse E1-B's saved training run when its settings match. [Runbook](RUNBOOK.md#experiment-2)

## Experiment 3 · Full runs pending

This is the main privacy, utility, and resource comparison. Compare E1-B with E3-A and E3-B. Initialize all three from the shared CNN checkpoint and keep batch size 1, one local step, seed, and client selection matched. The adapter is a residual `32 → 8 → 32` module initialized to zero output. This gives all CNN modes identical starting predictions. Report accuracy, macro-F1, trainable parameters, raw FP32 update bytes, and measured client memory. Report privacy metrics when compatible outputs are supplied.

| Mode | Trainable parameters | Raw FP32 payload per client update |
| --- | ---: | ---: |
| Full CNN | 2,354 | 9,416 bytes |
| Adapter and head | 618 | 2,472 bytes |
| Head only | 66 | 264 bytes |

The existing memory probe measures peak RSS of a fresh worker for one local batch on the host, including Python and PyTorch runtime memory. Compare it on the same host at the same thread count. E1-B already has a measured baseline of 379,486,208 bytes on macOS with four threads. Raw FP32 payload bytes describe the trainable tensors sent per update. They exclude protocol and serialization overhead. [Runbook](RUNBOOK.md#experiment-3)

## Repository map and continuation workflow

| File or path | Purpose |
| --- | --- |
| [ecg_data.py](ecg_data.py) | Dataset preparation, label mapping, normalization, and patient/client partitioning |
| [ecg_preview.py](ecg_preview.py) | ECG preview from a local record and its annotations |
| [ecg_federated.py](ecg_federated.py) | Model definitions, local steps, aggregation, metrics, and payload sizes |
| [prepare_setup.py](prepare_setup.py) | Regenerates the fixed dataset, checkpoint, and setup checks |
| [run_federated.py](run_federated.py) | Runs the training and utility side of a named experiment case |
| [score_waveforms.py](score_waveforms.py) | Scores already paired waveform outputs and optionally plots an overlay |
| [requirements.txt](requirements.txt) | Python dependency versions used by the local workflow |
| `data/raw/mitdb/` | Official raw dataset files in the current workspace |
| `outputs/runs/<group>/<run-id>/` | Configuration, metrics, schedules, checkpoints, and figures for completed runs |

1. Read this file and check `STATUS.md` against the saved results before continuing. On the same workspace, use `.venv-ecg` and the canonical setup bundle. In a new checkout, transfer the necessary run artifacts or regenerate setup using the runbook. The raw dataset, local environment, and outputs are ignored by Git. Keep the pseudonym mapping in local metadata when sharing artifacts.
2. Run only the requested project part. Verify the inputs before starting and use fresh run IDs. For the remaining Experiment 1 work, check whether compatible supplied waveform pairs are available and score them when present. Experiment 2 and Experiment 3 training can run with the existing setup when requested.
3. The agent should run the commands, verify the results, and give the user viewable links. Save effective settings, metrics, plots, and checkpoints as applicable. Verify run identity, seeds, checkpoints, sample and patient counts, and the figures before marking a part complete. Update `STATUS.md`, `REPORT.md`, and `RUNBOOK.md` after a run. Keep setup probes and experiment evidence labeled by their actual purpose.

### Prompt to start a new chat

```text
Read PROJECT_CONTEXT.md, STATUS.md, REPORT.md, and RUNBOOK.md in this
repository. Continue only the project part I name. Reuse the canonical
setup and verified results where the settings match. Run the requested
training or post-hoc evaluation yourself, save the artifacts, and update
the status, methodology/results log, and runbook. Give me links so I can
view the figures, tables, and methodology directly. If required evidence
is missing, identify the missing input and keep its status pending.
```
