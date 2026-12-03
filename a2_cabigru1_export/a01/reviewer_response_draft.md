# Draft response to the shared major comment

We thank the reviewers for pointing out that the original DPT-AFT comparison changed supervised augmentation and training duration together. The revised protocol tests synthetic pretraining, on-the-fly augmentation, and the supervised training budget in a full 2³ factorial design. It pairs the eight conditions across five seeds and uses the same CABiGRU backbone, classification head, subject partitions, training-only normalization, and validation-based checkpoint selection throughout.

The audited dataset contains 55 training, 10 validation, and 29 test participants. The standard and extended conditions have fixed budgets of 36,000 and 144,000 supervised optimizer updates. Augmentation acts on real training windows before normalization. Each pretrained condition starts from the same synthetic-only encoder as the other pretrained conditions with the corresponding seed.

The primary contrast compares DPT-AFT with training from scratch under the same augmentation and extended budget (E8 minus E4). The planned analysis reports balanced accuracy and its paired 95% participant bootstrap interval for that contrast, the other simple contrasts, and all factorial effects. Seed variability, Holm-adjusted paired tests, and the separate compute cost of pretraining accompany these estimates.

**Draft status.** Insert the observed E8–E4 difference and interval, briefly summarize the main effects and interactions, and state the measured pretraining cost after the 40 runs pass validation.
