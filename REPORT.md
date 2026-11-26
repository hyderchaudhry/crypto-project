# Federated ECG methodology and results

**Research question.** How does resource-efficient local training on federated IoT devices affect the ability of an honest-but-curious central server to reconstruct private ECG signals from client updates?

## Setup

### Methodology

The study uses the publicly available MIT-BIH Arrhythmia Database v1.0.0 for a strictly academic software simulation. The local copy was verified against all 704 published SHA-256 entries. Preprocessing uses the MLII lead at 360 Hz. Records `102` and `104` were excluded because that lead is unavailable. Records `201` and `202` were grouped as one subject. [PhysioNet dataset](https://physionet.org/content/mitdb/1.0.0/) · [Academic-use notice](README-ACADEMIC.md)

Each window contains 256 samples before the reference beat annotation and 256 samples starting at it. Incomplete and nonfinite windows were excluded. The two classes are normal beat (symbol `N`) and selected non-normal beats (symbols `L, R, A, a, J, S, V, E, F, e, j`). Other annotations were excluded. The scalar mean and standard deviation were fitted on training windows and then applied to all splits.

The reporting cohort assigns one pseudonym to each included subject, including subjects with multiple recordings. The source identifiers are retained in the setup manifest for reproducibility. [Pseudonymous cohort table](outputs/runs/setup/patient-aliases/cohort.csv)

A seeded patient-level split (`2026`) places 26 subjects in training, 9 in validation, and 10 in test. Training records were assigned to 20 clients by subject. The model uses three convolutional layers with 8, 16, and 32 output channels, global max pooling, and a two-class head. Centralized pretraining used eight CPU epochs, batch size 128, plain SGD at `0.01`, and cross-entropy. Inverse-frequency sampling was applied to the training fold during pretraining. The shared checkpoint was selected by validation macro-F1. The test split is reserved for downstream evaluation.

A federated round gives selected clients the same starting model, runs the configured SGD steps locally, and averages trainable parameter deltas weighted by batch size. Multi-step rounds reuse the selected batch. For the adapter mode, a residual `32 → 8 → 32` adapter is initialized to zero output. The adapter and head modes start with the same predictions as the full CNN.

### Results

| Partition | Subjects | Windows | Normal | Selected non-normal |
| --- | ---: | ---: | ---: | ---: |
| Train | 26 | 55,669 | 45,576 | 10,093 |
| Validation | 9 | 22,170 | 17,055 | 5,115 |
| Test | 10 | 23,265 | 12,097 | 11,168 |
| **Total** | **45** | **101,104** | **74,728** | **26,376** |

The ECG preview shows 512 samples from patient `P001`, with the beat annotation at time zero. [Pseudonymous ECG preview](outputs/runs/setup/patient-aliases/figures/ecg-preview.png) · [Preview CSV](outputs/runs/setup/patient-aliases/preview.csv)

The shared checkpoint selected at epoch 8 achieved 86.60% accuracy and 0.7839 macro-F1 on 22,170 validation windows. The validation confusion matrix was `[[16433, 622], [2348, 2767]]`, with true classes in rows and predicted classes in columns. The final setup uses global max pooling and batch size 128 after earlier preparation checks showed weak validation performance. This was a setup decision made before running the three experiments.

All six settings passed a one-round smoke check with 10 participating clients. A two-client check verified one-step and five-step aggregation against independently trained local models. Shared initialization, frozen tensors, FP32 payload sizes, and the peak RSS measurement path were verified. The waveform scorer passed checks on identical, inverted, and constant synthetic waveforms.

[Pretraining metrics](outputs/runs/setup/mitdb-v1-seed2026-cnn/metrics.csv) · [Pretraining curves](outputs/runs/setup/mitdb-v1-seed2026-cnn/figures/pretraining.png) · [Setup metrics and checks](outputs/runs/setup/mitdb-v1-seed2026-cnn/metrics.json) · [Run configuration](outputs/runs/setup/mitdb-v1-seed2026-cnn/config.json)

## Experiment 1

**Question.** Can an individual ECG waveform be reconstructed from a single-client update under the batch-size-1, one-step setting? E1-A is the MLP proof of concept. E1-B is the CNN case used as the intended baseline for Experiments 2 and 3. This experiment records classification utility alongside the reconstruction evidence.

| Work item | Status | Evidence or next input |
| --- | --- | --- |
| Fixed ECG data, patient split, and client schedule | Complete | Setup manifest and the two saved round logs |
| E1-A MLP and E1-B CNN federated training | Complete | Two 30-round runs with final checkpoints |
| Classification utility and payload verification | Complete | Recomputed validation and held-out test metrics |
| Waveform scorer | Ready | Verified on identical, inverted, and constant waveform pairs |
| Generate reconstructed ECGs from client updates | **Codex can’t perform this step** | Reconstruction outputs must be supplied |
| ECG reconstruction evaluation | Waiting for supplied outputs | Paired originals and reconstructions for both cases, provenance, and convergence logs when available |
| Experiment conclusion | Pending | Case-level results and overlays from the supplied evidence |

### Methodology

E1-A started from a seeded random MLP initialization. E1-B started from the epoch-8 shared CNN checkpoint. Both trained all parameters with cross-entropy and one plain SGD step at `0.01` per client, using batch size 1. Each ran 30 rounds with 10 clients per round and seed `2026`. The two runs used identical client selections and batch sampling settings, with all 20 clients participating across the 30 rounds.

Validation used 22,170 windows from 9 held-out subjects at round zero and after each round. Test evaluation used the round-30 checkpoint and 23,265 windows from a separate set of 10 subjects. I verified the client schedules and independently recomputed final confusion matrices and metrics from the saved checkpoints.

### Training and utility results

| Configuration | Final validation accuracy | Final validation macro-F1 | Test accuracy | Test macro-F1 | FP32 payload per client |
| --- | ---: | ---: | ---: | ---: | ---: |
| E1-A · MLP | 77.52% | 0.4634 | 54.15% | 0.4002 | 131,848 bytes |
| E1-B · Full CNN | 79.64% | 0.5522 | 64.57% | 0.6274 | 9,416 bytes |

The CNN's validation macro-F1 varied across rounds and ended at 0.5522, down from 0.7839 at initialization. The MLP and CNN had different starting weights and pretraining histories, which limits the utility comparison. A separate one-client RSS probe for the E1-B resource baseline recorded 379,486,208 bytes on macOS, including Python and PyTorch runtime memory.

[MLP curve](outputs/runs/experiment-1/E1-A-seed2026/figures/validation.png) · [MLP metrics](outputs/runs/experiment-1/E1-A-seed2026/metrics.json) · [CNN curve](outputs/runs/experiment-1/E1-B-seed2026/figures/validation.png) · [CNN metrics](outputs/runs/experiment-1/E1-B-seed2026/metrics.json)

### Reconstruction evaluation

> **Step Codex can’t perform.** Implementing or running gradient inversion to generate reconstructed ECGs from client updates. Codex can validate supplied original and reconstructed waveform pairs, calculate metrics, and produce plots.

**Pending.** The workspace contained no compatible supplied waveform pairs or convergence traces. The privacy question remains open until comparable reconstruction outputs are available.

1. **Collect the evidence.** Obtain an original and reconstructed 512-sample waveform for each supplied sample, with a sample ID and pseudonymous patient label. Keep E1-A and E1-B bundles separate. Record their source, model checkpoint or round, preprocessing, signal units, and any documented label assumptions and reconstruction budget. Request the set of attempted sample IDs and any available convergence histories so failures and missing outputs can be counted.
2. **Check compatibility.** Confirm that each pair represents the same sample on an aligned time grid and amplitude scale. Use multiple windows from multiple subjects. Use a matched set of reference windows for a direct E1-A versus E1-B comparison when available. Document any differences in sample selection, initialization, settings, or budget. External evidence that cannot be tied to these runs can be reported separately with its own context.
3. **Score and visualize.** Compute MSE and Pearson correlation for each valid pair and save the per-window scores. Summarize the distributions and sample and patient counts for each configuration. List missing pairs, failed attempts, and undefined correlations separately. Use an overlay selection rule set before viewing the figures, such as the example nearest median MSE for each case. Plot supplied convergence histories with their recorded metric and iteration axis.
4. **Close the experiment.** Record the saved score and figure paths, the limitations of the evidence, and what the results support under the tested assumptions. Keep the classification training curves and reconstruction convergence curves separately labeled. Reuse E1-B as a reconstruction baseline only when its evidence matches the later comparison protocol.

Experiment 1 is complete when both cases have traceable waveform evidence across multiple subjects, a metric table, representative overlays, and a documented conclusion. Record convergence plots when logs are supplied and mark their availability in the results. [Scoring inputs and commands](RUNBOOK.md#experiment-1)

## Experiment 2

**Pending.** Compare E1-B at `1/1`, E2-A at `4/1`, and E2-B at `4/5`, where the two numbers are batch size and local steps. For E2-A and E2-B, hold the starting checkpoint, client selections, and four sampled windows per client fixed.

## Experiment 3

**Pending.** Compare E1-B with E3-A (adapter and head) and E3-B (head only) from the common checkpoint, with one sample and one step. Measure classification accuracy, macro-F1, trainable parameters, payload bytes, and memory. Score compatible supplied waveform pairs for the privacy comparison.
