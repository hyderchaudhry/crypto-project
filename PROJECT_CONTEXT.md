# Federated ECG privacy study · Project context and handoff

**Last verified 1 December 2026.** Start here when continuing the project in a new chat, agent, or workspace. [STATUS.md](STATUS.md) tracks progress, [RUNBOOK.md](RUNBOOK.md) contains commands and viewing options, and [REPORT.md](REPORT.md) contains the cumulative methodology and verified results.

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

The local download passed all 704 published checksums. Records `102` and `104` lack MLII and were excluded. Records `201` and `202` represent the same subject and were grouped together. A window contains 256 samples before its annotation and 256 samples starting at it. Class 0 is annotation `N`. Class 1 comprises `L, R, A, a, J, S, V, E, F, e, j`. The scalar mean and standard deviation are fitted on training windows and applied to every split. Reporting uses patient aliases `P001`–`P045`; source record IDs remain in the local reproducibility metadata. Alias labels are pseudonyms, and waveforms remain linkable to the public source. [PhysioNet dataset](https://physionet.org/content/mitdb/1.0.0/)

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
| E1-A | MLP, seeded random | 1 | 1 | Full | Complete (30-round training + 30-sample reconstruction evaluation) |
| E1-B | TinyCNN, shared checkpoint | 1 | 1 | Full | Complete (30-round training + 30-sample reconstruction evaluation) |
| E2-A | TinyCNN, shared checkpoint | 4 | 1 | Full | Complete (30-round training + 120-window reconstruction evaluation) |
| E2-B | TinyCNN, shared checkpoint | 4 | 5 | Full | Complete (30-round training + 120-window reconstruction evaluation) |
| E3-A | TinyCNN, shared checkpoint | 1 | 1 | Adapter and head | Complete (30-round training, resources + 30-window reconstruction evaluation) |
| E3-B | TinyCNN, shared checkpoint | 1 | 1 | Head only | Complete (30-round training, resources + 30-window reconstruction evaluation) |

E1-B is the shared **training baseline**. Treat it as a baseline for reconstruction comparisons only when the supplied waveform evidence matches the conditions being compared. The single-step SGD setting is used for both E1 cases, E2-A, and both adaptation modes. E2-B uses a multi-step local parameter update.

## Experiment 1 · Complete

The question is whether the single-example setting yields a recognizable ECG reconstruction. The completed runs used identical client schedules, batch size 1, one local SGD step, seed `2026`, and all 30 rounds. The final checkpoints were independently reloaded to reproduce their metrics on 22,170 validation windows and 23,265 held-out test windows.

| Configuration | Round-30 validation accuracy | Validation macro-F1 | Held-out test accuracy | Test macro-F1 |
| --- | ---: | ---: | ---: | ---: |
| E1-A · MLP | 77.52% | 0.4634 | 54.15% | 0.4002 |
| E1-B · CNN | 79.64% | 0.5522 | 64.57% | 0.6274 |

The CNN started at validation macro-F1 0.7839 and finished at 0.5522. Utility was measured at round 30. The different initializations and pretraining histories limit any architecture-only interpretation.

The reconstruction evaluation is complete as a proof of concept for 30 matched reference windows from 21 patients in rounds 1–3. An independent audit matched both reference arrays to the prepared dataset, recomputed the per-window scores, and verified the convergence records and overlay selections. Each case has 30 scoreable pairs, and its saved inferred labels agree with the true labels on all 30. **E1-A (MLP)** had median MSE `7.17e-8` and median Pearson `r = 1.0000`. **E1-B (TinyCNN)** had median MSE `1.3506` and median Pearson `r = -0.0085`. The gap describes the configurations as tested. Architecture and pretraining both changed, and the reconstruction panel covers one seed and three early rounds. [E1-A training metrics](outputs/runs/experiment-1/E1-A-seed2026/metrics.json) · [E1-B training metrics](outputs/runs/experiment-1/E1-B-seed2026/metrics.json) · [E1 comparison summary](outputs/runs/experiment-1/E1-comparison-summary/comparison_summary.json) · [Experiment 1 results](REPORT.md#experiment-1)

## Experiment 2 · Complete

Compare **E1-B versus E2-A** for the batch-size change and **E2-A versus E2-B** for the local-step change. Both E2 cases completed 30 rounds from the shared pretrained CNN, using the same ordered client schedule and matched 4-window batches. The five-step client repeated its batch. Held-out macro-F1 values were 0.6274 for E1-B, 0.6670 for E2-A, and 0.6367 for E2-B, independently reproduced from the saved checkpoints.

The privacy artifact audit verified 120 scoreable windows from 24 patients across 30 matched client batches in rounds 1–3. E2-A recorded median MSE 1.1315 and median Pearson correlation 0.0364. E2-B recorded 1.1488 and 0.0221. Both cases had weak waveform agreement under the tested protocol. Raw matched label accuracy was 64.2% and 65.0%, below the 72.5% majority-class reference for the E2 panel. E1-B used a different sample panel and evaluation protocol, so its privacy metrics provide a descriptive reference. [Experiment 2 results and audit](REPORT.md#experiment-2) · [E2 privacy comparison](outputs/runs/experiment-2/E2-privacy-comparison/comparison_summary.json) · [Runbook](RUNBOOK.md#experiment-2)

## Experiment 3 · Complete

This is the main privacy, utility, and resource comparison. E3-A and E3-B completed 30 rounds with E1-B's starting CNN checkpoint, batch size 1, one local step, seed, client schedule, and batch selection. The residual `32 → 8 → 32` adapter initialized to zero output. The audit verified the intended tensor updates, the unchanged E3 backbones, and the final checkpoint metrics. Held-out macro-F1 was 0.6274 for E1-B, 0.6808 for E3-A, and 0.6804 for E3-B.

| Mode | Trainable parameters | Raw FP32 payload per client update |
| --- | ---: | ---: |
| Full CNN | 2,354 | 9,416 bytes |
| Adapter and head | 618 | 2,472 bytes |
| Head only | 66 | 264 bytes |

One-batch peak RSS was 361.9, 359.1, and 359.3 MiB for E1-B, E3-A, and E3-B on macOS with four threads. These are host-process values that include Python and PyTorch. The raw FP32 payload counts cover trainable tensors.

The privacy audit verified the same 30 reference windows from 21 patients across E1-B, E3-A, and E3-B in rounds 1–3. All three cases produced 30 scoreable waveform pairs and 30 matching inferred labels. Median MSE was 1.3506, 1.7301, and 1.6569, respectively. Median Pearson correlation was `-0.0085`, `0.0089`, and `0.0116`. These values describe weak waveform agreement on the tested panel. The adapter and head-only cases reduced the FP32 update size by 73.75% and 97.20%, respectively. Their resource savings and single-seed utility results are verified, and the matching label counts limit a privacy benefit claim. [Experiment 3 audit and conclusions](REPORT.md#experiment-3) · [Privacy comparison summary](outputs/runs/experiment-3/E3-privacy-comparison/comparison_summary.json) · [Runbook](RUNBOOK.md#experiment-3)

## Repository map and continuation workflow

| File or path | Purpose |
| --- | --- |
| [ecg_data.py](ecg_data.py) | Dataset preparation, label mapping, normalization, and patient/client partitioning |
| [ecg_preview.py](ecg_preview.py) | ECG preview from a local record and its annotations |
| [ecg_federated.py](ecg_federated.py) | Model definitions, local steps, aggregation, metrics, and payload sizes |
| [prepare_setup.py](prepare_setup.py) | Regenerates the fixed dataset, checkpoint, and setup checks |
| [run_federated.py](run_federated.py) | Runs the training and utility side of a named experiment case |
| [reconstruct_waveforms.py](reconstruct_waveforms.py) | Replays single-client updates and runs gradient inversion to build paired bundles (E1) |
| [reconstruct_experiment2.py](reconstruct_experiment2.py) | Replays batch-4 1-step/5-step updates, unrolled inversion, and bipartite pairing (E2) |
| [reconstruct_experiment3.py](reconstruct_experiment3.py) | Replays single-client updates and runs gradient inversion for E3-A and E3-B (E3) |
| [score_waveforms.py](score_waveforms.py) | Scores already paired waveform outputs and optionally plots an overlay |
| [summarize_experiment1.py](summarize_experiment1.py) | Checks cross-case bundle compatibility and plots E1 convergence, overlays, and distributions |
| [summarize_experiment2.py](summarize_experiment2.py) | Verifies and plots Experiment 2 classifier utility across E1-B, E2-A, and E2-B |
| [summarize_experiment2_privacy.py](summarize_experiment2_privacy.py) | Checks E2 bundle compatibility and plots convergence, overlays, and distributions |
| [summarize_experiment3.py](summarize_experiment3.py) | Checks matched E3 training settings and compares utility and resource results |
| [summarize_experiment3_privacy.py](summarize_experiment3_privacy.py) | Checks 3-way E3 bundle compatibility and plots convergence, overlays, and distributions |
| [requirements.txt](requirements.txt) | Python dependency versions used by the local workflow |
| `data/raw/mitdb/` | Official raw dataset files in the current workspace |
| `outputs/runs/<group>/<run-id>/` | Configuration, metrics, schedules, checkpoints, and figures for completed runs |

1. Read this file and check `STATUS.md` against the saved results before continuing. On the same workspace, use `.venv-ecg` and the canonical setup bundle. In a new checkout, transfer the necessary run artifacts or regenerate setup using the runbook. The raw dataset, local environment, and outputs are ignored by Git. Keep the pseudonym mapping in local metadata when sharing artifacts.
2. Run the requested project part. Verify the inputs before starting and use fresh run IDs. Experiments 1, 2, and 3 are complete for their planned scope.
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
