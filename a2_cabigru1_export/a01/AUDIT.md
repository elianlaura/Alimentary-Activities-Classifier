# A01 input and experiment audit

The active repository is `Deo-Classifier`, whose root README and `src/` describe the older pipeline. The corrected dataset and scripts used for A01 are in the local `a2_cabigru1_export/` export. Its README, `controlled/` documentation, `code/scripts/`, `code/deo/`, `reference_results/` and archived run directories establish the protocol and historical comparisons. The base Git revision is `d8748dde982ca3c6eea66876a632882e2efc3d24`. The run contracts additionally hash the export scripts used by A01.

## Real inputs

The audited version is `deo_dedup`, dataset ID `c5f42ce592af4e6ba732e1a8877aa9cf9b10fc89880c500958a31e1f421c66e6`. It contains 157,279 windows after removal of 89,050 duplicates. Exact split identifiers, participant IDs, raw source hash and input file hashes are in [audit.json](audit.json). Every participant belongs to exactly one partition. The manuscript's 60/10/29 totals 99 and is inconsistent with the 94-participant dataset.

| Partition | Participants | Windows | Drink | Eat | Other |
|---|---:|---:|---:|---:|---:|
| Train | 55 | 92,053 | 6,399 | 6,697 | 78,957 |
| Validation | 10 | 16,774 | 1,192 | 1,197 | 14,385 |
| Test | 29 | 48,452 | 3,354 | 3,532 | 41,566 |

All windows have shape 500 × 9 and finite values. The audit recomputed the normalization from training windows and matched the exported per-axis means, standard deviations and counts.

## Synthetic inputs

A01 reuses the exported PaD-TS attention corpus `attn_gen/data/corpus_diff_attn_x1` with 6,548 drink and 6,548 eat windows. Each class has its own 100,000-step generator trained on 24-sample segments. The audit matched all exported generator input segments against segments reconstructed from the corrected training subjects and verified the original export checksums for both generator checkpoints, corpus arrays and provenance records. The sample-shard metadata and export recipe link the corpus to the generator checkpoints. Only the metadata for the intermediate sampled shards was exported, so the audit did not replay sampling byte for byte.

The historical BiGRU corpus has a volume and class manifest. Its local export lacks the corresponding generator subject and training-input records, so A01 uses the better documented attention corpus. This choice was made from provenance, before A01 evaluation. Historical encoders used corpus-specific normalization, sigmoid reconstruction, real-validation reconstruction monitoring or different update budgets. A01 therefore trains five encoders with a single corrected pretraining recipe and reuses the fixed corpus and generator artifacts.

## Historical runs

The [inventory](inventory.csv) records 373 archived completion records, their paths, artifact files and reasons for exclusion. No record met the full A01 contract. Historical classifier runs typically retained raw sensor inputs, adaptive learning rate and early stopping. Standard and augmented extended runs also used different stopping monitors. Archived predictions lack the immutable window IDs required for a verified paired analysis.

| Cells | Closest evidence in the local export | A01 reuse |
|---|---|---|
| E1 | Five SCR reference runs, with checkpoints or predictions as listed in the inventory | No |
| E5 | Five standard diffusion runs in `runs_sel5/` and five standard attention runs in `runs_attn/` | No |
| E8 | Historical A2 and attention A2 runs, plus volume and seed sweeps | No |
| E2, E3, E4, E6, E7 | No certified matching run | No |

The manuscript reference balanced accuracies of 86.47%, 88.27% and 90.09% for E1, E5 and E8 are historical context. The 50/200 epoch ceilings come from those historical recipes. The fixed budgets, common validation criterion, constant learning rate and train-only normalization are deliberate A01 controls. The corrected learning rate is the value used by the repository's train-normalized supervised script.

Historical L40S fits took about 18–26 seconds per epoch. At that rate, the 5,000 supervised epochs would require about 25–36 GPU-hours before pretraining, final inference and checkpoint overhead. This is a planning estimate from different recipes. A01 records actual compute time for each stage, and the first production epochs provide a better runtime estimate.
