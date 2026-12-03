# A01 completed factorial study

E8 minus E4: -0.34 percentage points, paired subject-bootstrap 95% CI [-1.13, 0.25]; paired t(4)=-0.8730340325920253, Holm-adjusted p=1. The interval includes zero; this does not establish equivalence.

All 40 runs satisfy the frozen protocol. See a01/README.md and a01/AUDIT.md for methods and provenance. aggregate.csv reports mean and sample SD over five training seeds; comparisons.csv reports 19 planned contrasts. Twenty thousand paired resamples draw test subjects with replacement, retain every window, pool class counts within each seed, then average paired differences over the fixed five seeds. The same subject draw is used for every condition and seed. These intervals describe participant sampling uncertainty conditional on the trained seeds, not seed sampling uncertainty. The complementary t-tests have four degrees of freedom; Holm correction covers all 19 contrasts.

Main effects are averaged high-minus-low differences. Two-way interactions are difference-in-differences averaged over the third factor; the three-way interaction is a difference of those differences. Positive or negative interactions describe departures from additivity on the BA percentage-point scale. They are not mechanisms or proof of equivalence.

Limitations: one fixed subject split; five seeds; correlated repeated windows within participants; fixed generator and corpus; historical sample shards are unavailable for byte-for-byte corpus replay; no energy measurement. The attention generator and train-normalized linear reconstruction differ from historical recipes, so historical scores are not pooled. Inspect all confidence intervals and compute_cost.json when judging complementary benefits and additional cost.
