# Federated ECG privacy study

**Research question.** How does resource-efficient local training on federated IoT devices affect the ability of an honest-but-curious central server to reconstruct private ECG signals from client updates?

This file tracks implementation status. Start with the [project context and handoff](PROJECT_CONTEXT.md) in a new chat or workspace. The [runbook](RUNBOOK.md) has commands and viewing options. The [methodology and results log](REPORT.md) records the methods used and evidence produced. The [academic-use notice](README-ACADEMIC.md) documents the project scope and dataset access.

## Setup

**Complete.** Verified MIT-BIH v1.0.0, built the patient-disjoint dataset, trained the shared CNN checkpoint, and ran one-round checks for all six configurations through the training command. The setup used Python 3.13 and PyTorch on CPU. [PhysioNet dataset](https://physionet.org/content/mitdb/1.0.0/)

The fixed dataset contains 101,104 beat-centered `1 × 512` MLII windows from 45 subjects. It saves separate training, validation, and test partitions. The 26 training subjects supply 20 simulated clients. The experiment defaults select 10 clients per round for 30 rounds, with plain SGD at `0.01` and cross-entropy loss.

The shared run is `mitdb-v1-seed2026-cnn`. Its selected checkpoint scored 86.60% validation accuracy and 0.7839 macro-F1. Open the [pseudonymous ECG preview](outputs/runs/setup/patient-aliases/figures/ecg-preview.png), [cohort aliases](outputs/runs/setup/patient-aliases/cohort.csv), [split and client counts](outputs/runs/setup/mitdb-v1-seed2026-cnn/class-counts.csv), [pretraining curves](outputs/runs/setup/mitdb-v1-seed2026-cnn/figures/pretraining.png), or [setup metrics and checks](outputs/runs/setup/mitdb-v1-seed2026-cnn/metrics.json).

## Experiment 1

**Training and utility evaluation complete. Reconstruction evaluation pending.** E1-A (MLP) and E1-B (full CNN) completed 30 rounds on the same client schedule, with batch size 1 and one local step. Their held-out test macro-F1 scores were 0.4002 and 0.6274, respectively. The E1-B run is the shared training baseline for later comparisons. Reconstruction scoring requires compatible supplied waveform pairs.

> **Step Codex can’t perform.** Implementing or running gradient inversion to generate reconstructed ECGs from client updates. Codex can score supplied waveform pairs and produce the tables and figures.

[E1-A metrics](outputs/runs/experiment-1/E1-A-seed2026/metrics.json) · [E1-B metrics](outputs/runs/experiment-1/E1-B-seed2026/metrics.json) · [Full plan, methodology, and results](REPORT.md#experiment-1)

## Experiment 2

**Pending.** Compare E1-B with E2-A at batch size 4 for one step and E2-B at batch size 4 for five steps. E2-A and E2-B will use matched client selections and the same four samples per client. E2-B repeats that batch for all five steps.

## Experiment 3

**Pending.** Compare E1-B with E3-A (adapter and head) and E3-B (head only), each with batch size 1 and one local step. The CNN modes load the shared checkpoint. Setup verified the parameter counts and FP32 payload sizes.

| CNN mode | Trainable parameters | Payload bytes per client update |
| --- | ---: | ---: |
| Full model | 2,354 | 9,416 |
| Adapter and head | 618 | 2,472 |
| Head only | 66 | 264 |
