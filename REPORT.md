# Federated ECG methodology and results

**Research question.** How does resource-efficient local training on federated IoT devices affect the ability of an honest-but-curious central server to reconstruct private ECG signals from client updates?

## Setup

### Methodology

The study uses the publicly available MIT-BIH Arrhythmia Database v1.0.0 for a strictly academic software simulation. The local copy was verified against all 704 published SHA-256 entries. Preprocessing uses the MLII lead at 360 Hz. Records `102` and `104` were excluded because that lead is unavailable. Records `201` and `202` were grouped as one subject. [PhysioNet dataset](https://physionet.org/content/mitdb/1.0.0/)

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
| Waveform scorer | Complete | Verified on identical, inverted, constant, and Experiment 1 paired bundles |
| Generate reconstructed ECGs from client updates | Complete | [reconstruct_waveforms.py](reconstruct_waveforms.py) on 30 matched Rounds 1–3 client updates |
| ECG reconstruction evaluation | Complete | Separate E1-A and E1-B scored bundles, provenance, and convergence traces |
| Experiment conclusion | Complete | Matched summary tables, overlays, convergence curves, and limitations below |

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

**Complete.** Using [reconstruct_waveforms.py](reconstruct_waveforms.py), single-client gradient inversion was evaluated on 30 matched client updates from Rounds 1–3 (`seed 2026`, batch size 1, 1 SGD step at `lr = 0.01`) spanning 21 pseudonymous training patients (25 class-0 normal windows and 5 class-1 selected non-normal windows). At each target round, the honest-but-curious server receives only the client parameter delta `Δθ = θ_local − θ_global`, computes `g_obs = −Δθ / lr`, infers the binary label analytically via iDLG (`argmin_c g_obs_bias[c]`), and runs 3 random restarts of 800 Adam steps (`lr = 0.05` with cosine annealing) followed by up to 5 L-BFGS steps (`max_iter = 50`, strong Wolfe line search) to minimize normalized L2 plus `0.5 × cosine` gradient-matching loss in standardized MLII z-score units (`mean_mv = -0.2976`, `std_mv = 0.4293`).

| Configuration | Attempted / Valid / Patients | iDLG label accuracy | Mean MSE | Median MSE (IQR) | Mean Pearson `r` | Median Pearson `r` (IQR) | Representative sample (nearest median MSE) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| E1-A · MLP | 30 / 30 / 21 | 30 / 30 (100%) | 0.000282 | 7.17e-8 (5.63e-7) | 0.999999 | 1.000000 (3.21e-8) | `r01-client-10-P044-idx065649` (MSE `6.80e-8`, `r = 1.0000`) |
| E1-B · Full CNN | 30 / 30 / 21 | 30 / 30 (100%) | 1.6701 | 1.3506 (0.8908) | -0.0039 | -0.0085 (0.1064) | `r02-client-13-P041-idx053942` (MSE `1.3236`, `r = 0.2739`) |

Both cases produced 30 finite, nonconstant waveform pairs, with zero missing pairs, failed attempts, or undefined Pearson correlations in the saved records. These are counts of scoreable outputs. The inference results matched the ground-truth label for all 30 samples in both cases. The original design assumed known labels. The completed runs used inferred labels, which happened to agree for every evaluated window.

**Artifact audit.** The two bundles contained identical reference waveforms, sample IDs, and patient IDs. The reference arrays matched their windows in the prepared dataset. Independently recomputed per-window MSE and Pearson correlation matched both score CSVs and the comparison table. The audit also verified the scoring input hashes, client membership and round coverage, nearest-median overlay selections, and terminal convergence records. The reconstruction generation procedure was represented by its saved configuration and logs. The audit independently checked the artifacts and scores.

**Conclusion and limitations.** The saved E1-A (MLP) waveforms nearly match their references under the tested protocol (median Pearson `r = 1.0000`, minimum `r = 0.999971`). E1-B (TinyCNN) had weak whole-waveform agreement (median `r = -0.0085`, range `-0.2681` to `+0.2852`). The model architecture and pretraining both changed between cases. The results show a difference between these two configurations, while the contribution of architecture remains unresolved. The reconstruction evidence covers one seed, the first three federated rounds, and 30 windows from 21 training patients, including 25 normal and 5 selected non-normal windows. Generalization to later rounds, other seeds, or other reconstruction protocols remains open. E1-B can serve as a reconstruction reference for later comparisons when their evidence uses compatible conditions.

- **Scored bundles:** [E1-A waveform scores](outputs/runs/experiment-1/E1-A-waveform-scores/metrics.json) ([CSV](outputs/runs/experiment-1/E1-A-waveform-scores/metrics.csv), [overlay](outputs/runs/experiment-1/E1-A-waveform-scores/figures/waveform-overlay.png)) · [E1-B waveform scores](outputs/runs/experiment-1/E1-B-waveform-scores/metrics.json) ([CSV](outputs/runs/experiment-1/E1-B-waveform-scores/metrics.csv), [overlay](outputs/runs/experiment-1/E1-B-waveform-scores/figures/waveform-overlay.png))
- **Reconstruction runs & convergence logs:** [E1-A config](outputs/runs/experiment-1/E1-A-reconstructions-r1to3/config.json) · [E1-A attempts](outputs/runs/experiment-1/E1-A-reconstructions-r1to3/attempts.csv) · [E1-B config](outputs/runs/experiment-1/E1-B-reconstructions-r1to3/config.json) · [E1-B attempts](outputs/runs/experiment-1/E1-B-reconstructions-r1to3/attempts.csv)
- **Matched comparison & convergence plots (separate from classifier validation):** [Comparison summary](outputs/runs/experiment-1/E1-comparison-summary/comparison_summary.json) · [Matched pairs CSV](outputs/runs/experiment-1/E1-comparison-summary/matched_pairs.csv) · [Matched overlays](outputs/runs/experiment-1/E1-comparison-summary/figures/matched-overlays.png) · [Reconstruction convergence](outputs/runs/experiment-1/E1-comparison-summary/figures/reconstruction-convergence.png) · [Metric distributions](outputs/runs/experiment-1/E1-comparison-summary/figures/metric-distributions.png)

## Experiment 2

**Pending.** Compare E1-B at `1/1`, E2-A at `4/1`, and E2-B at `4/5`, where the two numbers are batch size and local steps. For E2-A and E2-B, hold the starting checkpoint, client selections, and four sampled windows per client fixed.

## Experiment 3

**Pending.** Compare E1-B with E3-A (adapter and head) and E3-B (head only) from the common checkpoint, with one sample and one step. Measure classification accuracy, macro-F1, trainable parameters, payload bytes, and memory. Score compatible supplied waveform pairs for the privacy comparison.
