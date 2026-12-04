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

**Question.** How do larger batches and additional local SGD steps affect reconstruction quality and classification utility?

### Completed training and verification

Reused the verified E1-B baseline and ran E2-A and E2-B for 30 rounds at seed `2026`. All three used the same pretrained full CNN, patient split, client schedule, 10 clients per round, plain SGD at `0.01`, and cross-entropy. The one-step model delta is equivalent to a single SGD gradient update under these settings. E2-A and E2-B drew the same four windows for each scheduled client, as checked by replaying the seeded batch sampler. E2-B reused those four windows for all five steps. The batch-size comparison uses the same client schedule, with input windows sampled separately under each configured batch size.

Each round used the full validation split of 22,170 windows from 9 subjects. The final checkpoints were scored on 23,265 held-out windows from 10 subjects. Checkpoint re-evaluation independently reproduced the confusion matrices, loss, accuracy, and macro-F1 for all three cases. FP32 payload size was 9,416 bytes per participating client in all cases.

| Configuration | Batch | Local steps | Round-30 validation accuracy | Validation macro-F1 | Held-out accuracy | Held-out macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| E1-B · shared baseline | 1 | 1 | 79.64% | 0.5522 | 64.57% | 0.6274 |
| E2-A | 4 | 1 | 80.79% | 0.6093 | 66.92% | 0.6670 |
| E2-B | 4 | 5 | 80.69% | 0.6173 | 65.07% | 0.6367 |

Under this seed, increasing the batch size at one local step raised held-out macro-F1 by 0.0395. At batch size 4, five steps raised final validation macro-F1 by 0.0080 and lowered held-out macro-F1 by 0.0303 relative to one step. These are descriptive utility results from one training seed. The resulting model trajectories can diverge after the common starting checkpoint.

[Utility comparison figure](outputs/runs/experiment-2/utility-comparison-seed2026/figures/utility-comparison.png) · [Comparison CSV](outputs/runs/experiment-2/utility-comparison-seed2026/utility.csv) · [Shared settings](outputs/runs/experiment-2/utility-comparison-seed2026/config.json) · [E2-A saved metrics](outputs/runs/experiment-2/E2-A-seed2026/metrics.json) · [E2-B saved metrics](outputs/runs/experiment-2/E2-B-seed2026/metrics.json)

### Reconstruction and privacy evaluation

**Complete.** Using [reconstruct_experiment2.py](reconstruct_experiment2.py), multi-window unrolled update inversion was evaluated on 30 matched client batches from Rounds 1–3 (`seed 2026`, `batch_size = 4`, `lr = 0.01`), totaling `120` unique reference windows across `24` pseudonymous patients for both E2-A (`local_steps = 1`) and E2-B (`local_steps = 5`). Because a 4-window client update is permutation-invariant across samples in the batch and mixes class gradients, the honest-but-curious server observes only the client delta `Δθ = θ_local − θ_global`, unrolls `K` differentiable local SGD steps from `θ_global` via `torch.func.functional_call`, and jointly optimizes `(x_hat, y_logits)` over 3 random restarts of 600 Adam steps (`lr = 0.05` with cosine annealing) + 3 L-BFGS steps (`max_iter = 30`, strong Wolfe line search) to minimize normalized L2 + `0.5 × cosine` delta-matching loss in standardized MLII z-score units. Within each 4-window batch, each reconstructed slot was paired one-to-one with its reference window via exact minimum-MSE bipartite assignment across all `4! = 24` permutations.

| Configuration | Batch / Steps | Valid / Attempted / Patients | Label accuracy (batch exact count) | Mean MSE | Median MSE (IQR) | Mean Pearson `r` | Median Pearson `r` (IQR) | Representative sample (nearest median MSE) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| E1-B · baseline | 1 / 1 | 30 / 30 / 21 | 30 / 30 (100%; iDLG) | 1.6701 | 1.3506 (0.8908) | -0.0039 | -0.0085 (0.1064) | `r02-client-13-P041-idx053942` (MSE `1.3236`, `r = 0.2739`) |
| E2-A | 4 / 1 | 120 / 120 / 24 | 77 / 120 (64.2%; 7 / 30 batches) | 1.5972 | 1.1315 (1.0978) | 0.0406 | 0.0364 (0.1036) | `r02-client-04-P012-idx099670` (MSE `1.1315`, `r = 0.0391`) |
| E2-B | 4 / 5 | 120 / 120 / 24 | 78 / 120 (65.0%; 5 / 30 batches) | 1.6387 | 1.1488 (1.2198) | 0.0382 | 0.0221 (0.1055) | `r03-client-17-P039-idx079922` (MSE `1.1497`, `r = 0.0555`) |

**Artifact audit.** Both cases have 120 scoreable pairs from 30 client batches and 24 patients. The attempt logs show zero missing or failed pairs, and all Pearson correlations are defined. Both bundles have identical sample and patient IDs and reference arrays. The references match the prepared dataset. Independent scoring reproduced the per-window MSE and Pearson values, case summaries, label and batch counts, representative overlay choices, and terminal convergence scores. The input hashes and round and client metadata also agree. Generation provenance comes from the saved configurations and logs.

**Conclusion and comparability.** Both E2 cases showed weak whole-waveform agreement in the tested panel. On the matched E2 windows, five local steps had slightly higher median MSE (1.1488 versus 1.1315) and slightly lower median Pearson correlation (0.0221 versus 0.0364) than one step. The two runs shared a starting checkpoint, schedule, and input batches, and their model trajectories could diverge after initialization. These results describe one seed and three early rounds.

E1-B used 30 windows from 21 patients and a different label inference and pairing protocol. Its privacy results provide a descriptive reference. The observed label accuracy change from 100% to 64.2% or 65.0% combines those protocol and sample-panel differences with the batch-size change. The E2 panel contains 87 normal and 33 selected non-normal windows. Always predicting normal would score 72.5% raw label accuracy on that panel, above both E2 raw label scores. E2 waveform scores use one-to-one pairing selected against the references within each batch. The results leave the separate effect of batch size on privacy unresolved.

- **Scored bundles:** [E2-A waveform scores](outputs/runs/experiment-2/E2-A-waveform-scores/metrics.json) ([CSV](outputs/runs/experiment-2/E2-A-waveform-scores/metrics.csv), [overlay](outputs/runs/experiment-2/E2-A-waveform-scores/figures/waveform-overlay.png)) · [E2-B waveform scores](outputs/runs/experiment-2/E2-B-waveform-scores/metrics.json) ([CSV](outputs/runs/experiment-2/E2-B-waveform-scores/metrics.csv), [overlay](outputs/runs/experiment-2/E2-B-waveform-scores/figures/waveform-overlay.png))
- **Reconstruction runs & batch logs:** [E2-A config](outputs/runs/experiment-2/E2-A-reconstructions-r1to3/config.json) · [E2-A attempts](outputs/runs/experiment-2/E2-A-reconstructions-r1to3/attempts.csv) · [E2-A batches](outputs/runs/experiment-2/E2-A-reconstructions-r1to3/batches.csv) · [E2-B config](outputs/runs/experiment-2/E2-B-reconstructions-r1to3/config.json) · [E2-B attempts](outputs/runs/experiment-2/E2-B-reconstructions-r1to3/attempts.csv) · [E2-B batches](outputs/runs/experiment-2/E2-B-reconstructions-r1to3/batches.csv)
- **Matched comparison & convergence plots:** [Comparison summary](outputs/runs/experiment-2/E2-privacy-comparison/comparison_summary.json) · [Matched pairs CSV](outputs/runs/experiment-2/E2-privacy-comparison/matched_e2_pairs.csv) · [Matched overlays](outputs/runs/experiment-2/E2-privacy-comparison/figures/matched-overlays.png) · [Reconstruction convergence](outputs/runs/experiment-2/E2-privacy-comparison/figures/reconstruction-convergence.png) · [Metric distributions](outputs/runs/experiment-2/E2-privacy-comparison/figures/metric-distributions.png)

## Experiment 3

**Question.** How much communication can clients save by training fewer parameters, and how does that choice affect classification utility and waveform reconstruction?

### Completed training and resource measurements

Reused E1-B and ran E3-A and E3-B for 30 rounds. All three cases started from the same pretrained CNN and used seed `2026`, 10 clients per round, batch size 1, one local SGD step at `0.01`, and cross-entropy. The saved schedule and seeded batch replay matched across the three cases. E3-A added a residual `32 → 8 → 32` adapter initialized to zero output and trained it with the head. E3-B trained the head only. The starting predictions were identical on checked inputs. In the saved checkpoints, both E3 backbones were bit-for-bit unchanged and exactly the intended trainable tensors had changed.

I reloaded the final checkpoints and independently reproduced confusion matrices, loss, accuracy, and macro-F1 on 22,170 validation windows from 9 subjects and 23,265 test windows from 10 subjects. The FP32 payload counts cover the trainable tensors in one client update. The existing memory probe records peak RSS for one batch and one local step in a fresh macOS worker using four PyTorch threads. It includes the Python and PyTorch runtimes.

| Configuration | Validation accuracy | Validation macro-F1 | Test accuracy | Test macro-F1 | Trainable parameters | FP32 bytes per update | Peak RSS (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| E1-B · Full CNN | 79.64% | 0.5522 | 64.57% | 0.6274 | 2,354 | 9,416 | 361.9 |
| E3-A · Adapter and head | 83.09% | 0.6738 | 68.16% | 0.6808 | 618 | 2,472 | 359.1 |
| E3-B · Head only | 83.24% | 0.6798 | 68.09% | 0.6804 | 66 | 264 | 359.3 |

Relative to full CNN training, adapter plus head reduced the raw FP32 payload by 73.75%, and head only reduced it by 97.20%. Both variants had higher held-out macro-F1 under the tested seed. Their test macro-F1 values differed by about 0.0004. The single-probe peak RSS values were within 1% of the baseline and describe host-process memory. Quantifying small memory differences or device-level memory would require a different measurement protocol.

[Utility and resource figure](outputs/runs/experiment-3/utility-resource-comparison-seed2026/figures/utility-resource.png) · [Comparison CSV with RSS in bytes](outputs/runs/experiment-3/utility-resource-comparison-seed2026/utility-resource.csv) · [E3-A saved metrics](outputs/runs/experiment-3/E3-A-seed2026/metrics.json) · [E3-B saved metrics](outputs/runs/experiment-3/E3-B-seed2026/metrics.json) · [Reproduction commands](RUNBOOK.md#experiment-3)

### Reconstruction and privacy evaluation

**Complete.** E1-B, E3-A, and E3-B were evaluated on the same 30 reference windows from 21 pseudonymous training patients. The panel spans rounds 1–3 and contains 25 normal and 5 selected non-normal windows. The saved configurations record the same signal normalization, evaluation budget, and label availability. Each case used its own client updates and trainable tensor set. The test compares the three training modes on a matched panel.

| Configuration | Trainable params / Payload | Valid / Attempted / Patients | iDLG label accuracy | Mean MSE | Median MSE (IQR) | Mean Pearson `r` | Median Pearson `r` (IQR) | Representative sample (nearest median MSE) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| E1-B · Full CNN | 2,354 / 9,416 B | 30 / 30 / 21 | 30 / 30 (100%) | 1.6701 | 1.3506 (0.8908) | -0.0039 | -0.0085 (0.1064) | `r02-client-13-P041-idx053942` (MSE `1.3236`, `r = 0.2739`) |
| E3-A · Adapter + head | 618 / 2,472 B | 30 / 30 / 21 | 30 / 30 (100%) | 1.8721 | 1.7301 (1.0053) | 0.0105 | 0.0089 (0.0974) | `r03-client-07-P026-idx038417` (MSE `1.7457`, `r = -0.0456`) |
| E3-B · Head only | 66 / 264 B | 30 / 30 / 21 | 30 / 30 (100%) | 1.9403 | 1.6569 (0.8103) | 0.0193 | 0.0116 (0.0600) | `r01-client-12-P017-idx007874` (MSE `1.6346`, `r = 0.1370`) |

**Artifact audit.** All three cases produced 30 finite, nonconstant pairs with zero missing pairs, failed attempts, or undefined correlations. The bundles have identical reference arrays, sample IDs, patient aliases, and round/client assignments. The originals match the prepared dataset. Independent scoring reproduced the per-window MSE and Pearson values, case summaries, label counts, representative overlay selections, and terminal convergence scores. Input hashes and links to the shared checkpoint also verified. Generation provenance comes from the saved configurations and logs.

**Conclusion and limitations.** Adapter and head-only training reduced the raw FP32 update payload by 73.75% and 97.20%, respectively. Both achieved higher held-out macro-F1 than full CNN training in this run. Host peak RSS differed by less than 1% across the single-batch probes. Mean and median waveform MSE were higher for both reduced-parameter modes than for E1-B. Median Pearson correlations stayed close to zero for all three modes, and inferred labels matched the ground-truth labels for all 30 windows in each case. The experiment demonstrates a communication saving and weak whole-waveform agreement under this specific evaluation. Its one-seed, three-round reconstruction panel leaves broader privacy claims and causal explanations for the waveform results unresolved.

- **Scored bundles:** [E3-A waveform scores](outputs/runs/experiment-3/E3-A-waveform-scores/metrics.json) ([CSV](outputs/runs/experiment-3/E3-A-waveform-scores/metrics.csv), [overlay](outputs/runs/experiment-3/E3-A-waveform-scores/figures/waveform-overlay.png)) · [E3-B waveform scores](outputs/runs/experiment-3/E3-B-waveform-scores/metrics.json) ([CSV](outputs/runs/experiment-3/E3-B-waveform-scores/metrics.csv), [overlay](outputs/runs/experiment-3/E3-B-waveform-scores/figures/waveform-overlay.png))
- **Reconstruction runs & convergence logs:** [E3-A config](outputs/runs/experiment-3/E3-A-reconstructions-r1to3/config.json) · [E3-A attempts](outputs/runs/experiment-3/E3-A-reconstructions-r1to3/attempts.csv) · [E3-B config](outputs/runs/experiment-3/E3-B-reconstructions-r1to3/config.json) · [E3-B attempts](outputs/runs/experiment-3/E3-B-reconstructions-r1to3/attempts.csv)
- **Matched 3-way comparison & convergence plots:** [Comparison summary](outputs/runs/experiment-3/E3-privacy-comparison/comparison_summary.json) · [Matched pairs CSV](outputs/runs/experiment-3/E3-privacy-comparison/matched_e3_pairs.csv) · [Matched overlays](outputs/runs/experiment-3/E3-privacy-comparison/figures/matched-overlays.png) · [Reconstruction convergence](outputs/runs/experiment-3/E3-privacy-comparison/figures/reconstruction-convergence.png) · [Metric distributions](outputs/runs/experiment-3/E3-privacy-comparison/figures/metric-distributions.png)
