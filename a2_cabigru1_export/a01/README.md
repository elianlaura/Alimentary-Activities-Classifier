# SAC 2027 A01 — controlled factorial ablation

The experiment compares synthetic pretraining (P), supervised augmentation (A), and a longer supervised training schedule (T), using CABiGRU 1 and seeds 30–34. The primary comparison is E8 minus E4.

| ID | Configuration | P | A | T |
|---|---|:-:|:-:|:-:|
| E1 | SCR | Off | Off | Standard |
| E2 | SCR + Aug | Off | On | Standard |
| E3 | SCR + Ext | Off | Off | Extended |
| E4 | SCR + Aug + Ext | Off | On | Extended |
| E5 | DPT | On | Off | Standard |
| E6 | DPT + Aug | On | On | Standard |
| E7 | DPT + Ext | On | Off | Extended |
| E8 | DPT-AFT | On | On | Extended |

Each example comprises 500 samples at 100 Hz across nine axes. The common supervised protocol uses the exported CABiGRU 1 backbone, its deep classification head, Adam at a constant learning rate of 0.0003, inverse-frequency categorical focal loss (gamma 3), and batch size 128. Each epoch presents the same 92,053 training windows once in a seed-specific order and takes 720 updates, including the partial batch. Standard and extended runs take **36,000** and **144,000** updates respectively. All runs keep the first checkpoint with maximum validation balanced accuracy within the budget. The test set is evaluated after checkpoint selection.

Augmented conditions use the exported `Augmenter` on raw training windows, then apply the same train-fitted axis-wise z-score as the other conditions. Each transformation is activated independently per window with probability 0.5. Rotation uses a uniformly sampled axis and a signed uniform angle within ±30°, with the same matrix applied to all three sensors. Scaling uses one factor per sensor from a normal distribution with mean 1 and standard deviation 0.2. Gaussian noise has standard deviation 0.1 times the training standard deviation of each axis. Validation and test receive the fixed z-score only.

DPT conditions share one autoencoder per seed. Each reconstructs the fixed PaD-TS attention corpus for 20 epochs using RMSprop, MSE, a linear reconstruction head, batch size 256 and a learning rate of 0.0001. Each run uses 1,040 updates and retains the final checkpoint. Synthetic inputs and targets use the real training-subject normalization. Real windows play no part in the pretraining objective or checkpoint selection.

## Run

From the repository root with the exported `deo-tf` environment active:

```bash
python a2_cabigru1_export/a01/audit.py
python a2_cabigru1_export/a01/test_protocol.py
python a2_cabigru1_export/a01/plan.py --dry-run
python a2_cabigru1_export/a01/plan.py --submit --smoke
# After smoke_verified.json exists:
python a2_cabigru1_export/a01/plan.py --submit
```

The full launch submits five workers to the L40S partition by default and an analysis job that runs after all workers succeed. Each worker processes E4, E6, E7, E2, E3, E1, E5 and E8 in that order, creating its pretraining checkpoint before the first DPT condition. The launcher validates completed outputs and resumes the latest committed epoch of incomplete runs. If a run stops during an epoch, the next attempt repeats that epoch using saved optimizer and RNG state. Keep the source and inputs fixed while jobs run.

The [manifest](manifest.json) lists all 40 runs, seed, update budget, dataset and source hashes. The [audit](AUDIT.md) describes the inputs and archived results. The production outputs are under `runs_a01/` and the smoke outputs under `runs_a01_smoke*/`. Re-run the dry run to refresh manifest status or run `python a2_cabigru1_export/a01/analyze.py` to regenerate analysis after all runs complete.

## Analysis

Each production run saves its checkpoint, learning curve, timings, optimizer update count, software environment, predictions and metrics. Each prediction includes the dataset row ID, timestamp, participant ID, seed, ground truth, predicted class and probabilities. The full analysis verifies pairing across cells and seeds and reports mean and sample standard deviation over the five seeds.

Balanced accuracy is the macro average of class recalls. The paired bootstrap draws 29 participants with replacement 20,000 times. Each draw includes every window from each selected participant and applies the same participant multiplicities to every condition and seed. Confusion counts are pooled over each draw within a seed before computing balanced accuracy. Seed-specific paired differences are then averaged. The percentile intervals describe participant sampling uncertainty conditional on these five trained seeds. The complementary seed-paired t-tests use four degrees of freedom and Holm correction over the 12 simple contrasts and seven factorial effects.

Main effects are average high-minus-low differences across the other factors. Two-way interactions are differences in differences averaged over the third factor. The three-way interaction compares the two differences in differences across levels of the third factor. Effects and intervals are reported in percentage points. An interval that includes zero leaves the direction of the effect uncertain.

The analysis directory contains per-seed and aggregated CSVs, LaTeX tables, PDF plots, a compute-cost record, a scientific report and an English reviewer response.
