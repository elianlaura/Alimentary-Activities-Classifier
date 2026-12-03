# Controlled attention-PaD-TS volume experiment

This experiment isolates synthetic corpus volume from CABiGRU training duration. It reuses the nine existing attention-PaD-TS corpora and never retrains the diffusion generators or changes the original results.

## Fixed pretraining protocol

- CABiGRU autoencoder and sigmoid reconstruction output from the original attention sweep.
- RMSprop, learning rate `1e-4`, MSE objective, batch size 256.
- Exactly 23,500 optimizer updates and 6,016,000 window presentations per run.
- No early stopping; `autoencoder.keras` is the final-step checkpoint.
- Real-validation reconstruction MSE every 500 updates is diagnostic only.
- Resume checkpoint every 2,500 updates, including the optimizer and sampler state.
- Deterministic TensorFlow execution is requested and environment versions are recorded.
- The same normalization values, fitted only on the synthetic ×1 corpus, are used for every volume. This does not use real validation or test data.
- For each seed, one canonical initialization is generated on CPU and its exact weights file is loaded by every volume. This removes host/GPU-dependent initialization as a confound.

Each corpus contains equal numbers of drink and eat windows. Every full batch contains 128 windows from each class. Each class pool is shuffled independently; when exhausted, it is reshuffled and cycled. Thus every corpus is fully covered and smaller corpora repeat more often:

| Volume | Corpus windows | Unique corpus used | Mean presentations per window |
|---|---:|---:|---:|
| ×0.25 | 3,274 | 100% | 1,837.51 |
| ×0.5 | 6,548 | 100% | 918.75 |
| ×0.75 | 9,822 | 100% | 612.50 |
| ×1 | 13,096 | 100% | 459.38 |
| ×2 | 26,192 | 100% | 229.69 |
| ×5 | 65,480 | 100% | 91.88 |
| ×10 | 130,960 | 100% | 45.94 |
| ×20 | 261,920 | 100% | 22.97 |
| ×40 | 523,840 | 100% | 11.48 |

This is sampling with repetition across shuffled corpus passes, but without replacement within a pass for a given class.

## Downstream protocols

- DPT: the original non-augmented procedure, at most 50 epochs, selection by validation accuracy.
- DPT-AFT: the original strong rotation/scaling/noise augmentation, at most 200 epochs, selection by validation balanced accuracy.
- Both approaches for a given volume and seed load the same final-step pretrained autoencoder.
- Seeds 30–34 and the existing subject-disjoint split are unchanged.

## Execution

From the export directory:

```bash
bash controlled/run_controlled.sh --dry-run
bash controlled/run_controlled.sh
```

The submission chain runs:

1. Canonical CPU initialization checkpoints for seeds 30–34.
2. Phase A: seed 30 at ×0.25, ×1, and ×40.
3. A fail-fast gate checking exact updates, presentations, initialization, normalization, validation subset, and checkpoint policy.
4. All 45 pretraining runs and a second complete verification gate.
5. 45 DPT plus 45 DPT-AFT runs.
6. Statistical analysis and plots.

Re-running the command skips completed runs. Interrupted pretraining resumes from its most recent 2,500-update checkpoint.

## Output layout

```text
runs_attn_fixed23500/
  initialization/seed<seed>/
  pretrain/diff_attn_<volume>_fixed23500/seed<seed>/
    autoencoder.keras
    done.json
    validation_history.csv
    validation_indices.npy
    checkpoints/
  finetune/deo_dedup/<condition>/seed<seed>/
  inference/<condition>/seed<seed>/
  verification/
  analysis/
  logs/
  tasks/
```

The analysis writes per-seed CSV data, original-versus-controlled comparison tables, pretraining-budget records, paired Wilcoxon/Holm results, 10,000-replicate paired subject-bootstrap intervals, plots, and paper-oriented Results/Discussion text. Missing controlled runs are reported and cause analysis to stop; no result is estimated or substituted.
