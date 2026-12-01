# Federated ECG privacy study

**Research question.** How does resource-efficient local training on federated IoT devices affect the ability of an honest-but-curious central server to reconstruct private ECG signals from client updates?

This file tracks implementation status. Start with the [project context and handoff](PROJECT_CONTEXT.md) in a new chat or workspace for the academic scope and dataset access. The [runbook](RUNBOOK.md) has commands and viewing options. The [methodology and results log](REPORT.md) records the methods used and evidence produced.

## Setup

**Complete.** Verified MIT-BIH v1.0.0, built the patient-disjoint dataset, trained the shared CNN checkpoint, and ran one-round checks for all six configurations through the training command. The setup used Python 3.13 and PyTorch on CPU. [PhysioNet dataset](https://physionet.org/content/mitdb/1.0.0/)

The fixed dataset contains 101,104 beat-centered `1 × 512` MLII windows from 45 subjects. It saves separate training, validation, and test partitions. The 26 training subjects supply 20 simulated clients. The experiment defaults select 10 clients per round for 30 rounds, with plain SGD at `0.01` and cross-entropy loss.

The shared run is `mitdb-v1-seed2026-cnn`. Its selected checkpoint scored 86.60% validation accuracy and 0.7839 macro-F1. Open the [pseudonymous ECG preview](outputs/runs/setup/patient-aliases/figures/ecg-preview.png), [cohort aliases](outputs/runs/setup/patient-aliases/cohort.csv), [split and client counts](outputs/runs/setup/mitdb-v1-seed2026-cnn/class-counts.csv), [pretraining curves](outputs/runs/setup/mitdb-v1-seed2026-cnn/figures/pretraining.png), or [setup metrics and checks](outputs/runs/setup/mitdb-v1-seed2026-cnn/metrics.json).

## Experiment 1

**Complete as a proof of concept.** E1-A (MLP) and E1-B (TinyCNN) completed 30 federated rounds with the same client schedule, batch size 1, and one local SGD step. The held-out test macro-F1 scores were 0.4002 and 0.6274. The artifact audit independently verified reconstruction scores for 30 matched reference windows from 21 patients in rounds 1–3. Median MSE and Pearson correlation were `7.17e-8` and `1.0000` for E1-A, and `1.3506` and `-0.0085` for E1-B. Architecture and initialization differed together, so the comparison describes the two configurations as tested. E1-B is the shared training baseline for later experiments.

[E1-A training metrics](outputs/runs/experiment-1/E1-A-seed2026/metrics.json) · [E1-B training metrics](outputs/runs/experiment-1/E1-B-seed2026/metrics.json) · [E1-A waveform scores](outputs/runs/experiment-1/E1-A-waveform-scores/metrics.json) · [E1-B waveform scores](outputs/runs/experiment-1/E1-B-waveform-scores/metrics.json) · [E1 comparison summary](outputs/runs/experiment-1/E1-comparison-summary/comparison_summary.json) · [Full plan, methodology, and results](REPORT.md#experiment-1)

## Experiment 2

**Complete for the planned 30-round utility runs and rounds 1–3 privacy panel.** E2-A (batch 4, one step) and E2-B (batch 4, five steps) used the same client schedule and matched four-window batches. Held-out test macro-F1 was 0.6274 for E1-B, 0.6670 for E2-A, and 0.6367 for E2-B. The artifact audit reproduced the waveform scores for 120 matched windows from 24 patients. Median MSE and Pearson correlation were 1.1315 and 0.0364 for E2-A, and 1.1488 and 0.0221 for E2-B. E1-B provides a descriptive privacy reference because its sample panel and evaluation protocol differ.

[Utility comparison CSV](outputs/runs/experiment-2/utility-comparison-seed2026/utility.csv) · [Utility comparison figure](outputs/runs/experiment-2/utility-comparison-seed2026/figures/utility-comparison.png) · [E2-A waveform scores](outputs/runs/experiment-2/E2-A-waveform-scores/metrics.json) · [E2-B waveform scores](outputs/runs/experiment-2/E2-B-waveform-scores/metrics.json) · [E2 privacy comparison](outputs/runs/experiment-2/E2-privacy-comparison/comparison_summary.json) · [Methodology and results](REPORT.md#experiment-2)

## Experiment 3

**Complete for the planned 30-round utility runs and rounds 1–3 privacy panel.** E3-A (adapter and head) and E3-B (head only) finished training with the same starting CNN checkpoint, schedule, and one-window batches as E1-B. Held-out macro-F1 was 0.6274, 0.6808, and 0.6804 for E1-B, E3-A, and E3-B. The saved artifacts verified 30 matched waveform pairs from 21 patients for each case. Median Pearson correlation stayed near zero (`-0.0085`, `0.0089`, and `0.0116`), and the inferred labels matched the reference labels for 30 of 30 windows in all three cases. E3-A and E3-B cut the raw FP32 payload by 73.75% and 97.20%.

| CNN mode | Trainable parameters | Payload bytes per client update |
| --- | ---: | ---: |
| Full model | 2,354 | 9,416 |
| Adapter and head | 618 | 2,472 |
| Head only | 66 | 264 |

[Utility and resource comparison](outputs/runs/experiment-3/utility-resource-comparison-seed2026/figures/utility-resource.png) · [E3-A waveform scores](outputs/runs/experiment-3/E3-A-waveform-scores/metrics.json) · [E3-B waveform scores](outputs/runs/experiment-3/E3-B-waveform-scores/metrics.json) · [E3 privacy comparison](outputs/runs/experiment-3/E3-privacy-comparison/comparison_summary.json) · [Methodology and results](REPORT.md#experiment-3)
