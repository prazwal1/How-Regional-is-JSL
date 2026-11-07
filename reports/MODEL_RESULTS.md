# Model results (final data rules)

Written for: the project team and advisor. Numbers come from `outputs/runs/*/metrics.json` and `outputs/figures/` (a CSV sits next to each figure). The v1 results (any_hand rule, 12,016 crops, GRU and Transformer only) are kept in `outputs/runs_v1/`, `outputs/figures_v1/` and `reports/MODEL_RESULTS_v1.md`. Final data: 11,856 crops, 121 signers (`reports/DATA_DECISIONS.md`). Splits are by signer with partners together (tested). Differences under about 1 point are noise. n_signers is given with every group number.

## 1. v1 against final, headline numbers

| Quantity | v1 | Final | Change |
|---|---|---|---|
| Usable crops | 12,016 | 11,856 | -160 (dominant-hand rule, artifact, 6 idle crops) |
| GRU, unseen signers, top-1 (seed 0) | 70.8 | 70.9 | +0.1 |
| Transformer, unseen signers, top-1 (seed 0) | 72.8 | 73.3 | +0.5 |
| DTW k-NN, unseen signers, top-1 | 16.4 | 16.5 | +0.1 |
| GRU CV / LOPO / drop (3 seeds) | 70.4 / 67.4 / 3.0 | 70.2 / 67.1 / 3.1 | within noise |
| Transformer CV / LOPO / drop (3 seeds) | 71.8 / 68.7 / 3.1 | 71.5 / 68.9 / 2.6 | within noise |
| Gunma drop, GRU / Transformer | 9.3 / 8.0 | 9.5 / 7.1 | within noise |
| Link rho, mean of seeds, GRU / Transformer | 0.31 / 0.36 | 0.23 / 0.31 | lower, same sign |
| Mantel r (p, one-sided) | 0.26 (0.155) | 0.26 (0.154) | none |
| Same-prefecture effect on signer distance | -0.060 | -0.060 | none |
| Excess variation range | 0.014 to 0.145 | 0.017 to 0.150 | none |

No earlier conclusion is contradicted. The link is somewhat weaker than in v1 (section 5).

## 2. Models: unseen signers, CV, LOPO (top-1 / top-5 in %)

CV and LOPO use the same clips; only the training set differs. Neural models: mean (sd) over seeds 0 to 2. The single signer split is seed 0 only (1,964 clips, 20 signers). DTW k-NN is seed 0 only.

| Model | Unseen signers, single split | 5-fold signer CV | LOPO (7 prefectures) | Drop top-1 |
|---|---|---|---|---|
| DTW k-NN | 16.5 / 37.6 | 15.1 / 36.1 | 14.7 / 34.3 | 0.4 |
| GRU | 70.9 / 90.3 | 70.2 (0.25) / 89.4 | 67.1 (0.35) / 86.0 | 3.1 (0.5) |
| Pose Transformer | 73.3 / 89.8 | 71.5 (0.31) / 88.7 | 68.9 (0.62) / 85.4 | 2.6 (0.9) |
| Conformer | 74.6 / 89.9 | 73.2 (0.37) / 89.4 | 69.4 (0.14) / 85.8 | 3.8 (0.4) |

Chance is 1 / 5. The Conformer is best on every top-1 column. Its edge over the Transformer (1.7 points CV, 0.5 LOPO) is larger than the seed spread for CV and about the size of it for LOPO. DTW k-NN is a weak baseline and shows almost no drop, so it says nothing about regional structure. The Conformer uses 64 frames; Skobov and Bono used 100 frames and 27 classes, so the numbers are not comparable. Tuning used validation top-1 only, 4 configurations (validation 77.0, 76.9, 76.8, 76.2); the base configuration was kept.

Cost of an unseen prefecture, seed-averaged, 95% CI bootstrapped over signers (points of top-1):

| Group (signers) | GRU | Transformer | Conformer |
|---|---|---|---|
| All (121) | 3.1 [2.4, 3.8] | 2.6 [2.0, 3.3] | 3.8 [3.1, 4.5] |
| Gunma (20) | 9.5 [7.9, 11.2] | 7.1 [5.8, 8.5] | 9.4 [8.1, 10.9] |
| Fukuoka (16) | 2.4 [1.5, 3.4] | 2.1 [0.2, 3.9] | 3.3 [2.1, 4.5] |
| Ibaraki (20) | 2.7 [1.5, 3.8] | 2.4 [1.1, 3.8] | 2.9 [2.0, 3.9] |
| Ishikawa (14) | 1.9 [0.7, 3.2] | 0.6 [-1.0, 2.0] | 5.5 [3.7, 7.4] |
| Nara (20) | 1.6 [0.2, 3.0] | 2.1 [1.1, 3.0] | 1.9 [0.8, 3.0] |
| Nagasaki (16) | 0.4 [-1.3, 2.2] | 1.9 [0.2, 3.4] | 2.6 [1.2, 4.1] |
| Toyama (15) | 1.7 [0.5, 2.9] | 0.9 [-0.9, 2.4] | 0.1 [-0.9, 1.2] |

Gunma is the one clear outlier in all three models. The other prefectures change order between models, so do not read a ranking into them.

## 3. Sensitivity (Transformer, seed 0, top-1 in %, all 121 signers)

| Variant | CV | LOPO | Drop |
|---|---|---|---|
| Baseline (data_dominant) | 71.7 | 68.4 | 3.3 |
| any_hand rule | 71.6 | 68.9 | 2.7 |
| Per-signer standardization | 67.8 | 65.2 | 2.6 |
| Idle time before and after trimmed | 72.2 | 69.7 | 2.5 |

The data rule changes accuracy by 0.1 to 0.5 points. Per-signer standardization costs about 4 points, so it removes information that helps recognition, not only setup. Trimming idle time helps slightly (0.5 points CV, 1.3 LOPO), one seed. The v1 GRU ablation (raw against normalized, one hand against both) is unchanged and is one seed: nothing differs by more than about 1 point.

## 4. Why does Gunma lose so much? (`outputs/figures/12_*`, `14_*`)

Setup check, medians per prefecture: shoulder width in pixels and hand size are not outliers for Gunma (95 px against 90 to 97; hand span 35 against 34 to 37). Gunma is an outlier in clip duration (median 6.4 s, the longest) and in idle time after the sign (3.0 s against 0.4 to 2.1 elsewhere). Landmark jitter is lowest for Gunma and Ishikawa.

Drop per prefecture when a setup difference is removed (Transformer, seed 0, points; 95% CI over signers):

| Variant | Gunma drop (20 signers) | All prefectures (121 signers) |
|---|---|---|
| Baseline | 7.6 [5.6, 9.7] | 3.3 |
| Per-signer standardization | 7.8 [5.7, 10.0] | 2.6 |
| Idle time trimmed | 7.8 [5.5, 10.0] | 2.5 |
| any_hand rule | 8.2 [5.9, 10.7] | 2.7 |

**Conclusion: cannot separate setup from signing, but the setup variables we measured do not explain it.** The long idle tails are real, yet trimming them or standardizing each signer leaves the Gunma drop at 7.6 to 8.2. What remains is either signing (Gunma signs differ from the others) or a recording-session effect we did not measure, because region and session are the same thing here. The only evidence for the signing reading is that the setup fixes fail.

Is the Gunma loss on the high-variation words? Weakly. Per word, the Gunma drop against the variation score has Spearman rho 0.11 (GRU), 0.14 (Transformer), 0.16 (Conformer), none significant (p 0.12 to 0.28). In the top quartile of variation words the Gunma drop is larger than in the bottom quartile for all three models (GRU 12.6 against 6.1, Transformer 9.6 against 4.2, Conformer 14.1 against 5.2 points); other prefectures show 4 against about 0 points. Quartiles hold 25 words and are not tested.

## 5. RQ3 and the link (`outputs/figures/09_*`, `11_*`, `13_*`)

- Variation per word: 100 of 100 words significant against the permutation null (FDR 0.05), excess score 0.017 to 0.150, median 0.062. The gender and age stratified null gives the same ranking (rho 0.999). Dominant-hand-only DTW gives a similar ranking (Spearman 0.84 with the full score).
- Pairwise signer distance (7,200 pairs, 121 signers, bootstrap over signers): same prefecture -0.060 [-0.089, -0.032]. With the same-seat covariate it stays -0.060 [-0.089, -0.033], and same seat itself lowers distance by 0.173 [-0.221, -0.126], so camera side matters more than region. With the per-signer landmark-jitter gap added it is -0.051 [-0.080, -0.024] (jitter gap +2.2 [0.3, 4.5]): the region effect shrinks a little and does not vanish. Age gap per decade is 0.001 [-0.008, 0.011] and same gender -0.012 [-0.032, 0.004]: geography, not age. The dominant-hand-only distance shows the same pattern (same prefecture -0.075 [-0.115, -0.040]; -0.064 with seat and jitter).
- Mantel test, 7 prefectural government offices (GSI coordinates, queried 2026-11-06), exact permutation (5,040): Spearman r = 0.257, one-sided p = 0.154 (Pearson 0.329, p 0.110). With 7 points the test has very low power, so a null result is weak evidence of no gradient.

Link between per-word variation and per-word accuracy drop (CV minus LOPO), Spearman over 100 words. The 95% CI resamples signers and recomputes both per-word scores (2,000 draws; the null mean is fixed from the full data):

| Model | rho seeds 0 / 1 / 2 | Mean of seeds | Signer-bootstrap CI | Without Gunma | Dominant-hand score [CI] |
|---|---|---|---|---|---|
| GRU | 0.22 / 0.28 / 0.19 | 0.23 | [0.06, 0.29] | 0.21 | 0.03 [-0.10, 0.16] |
| Transformer | 0.27 / 0.28 / 0.39 | 0.31 | [0.11, 0.34] | 0.31 | 0.14 [-0.03, 0.23] |
| Conformer | 0.15 / 0.24 / 0.17 | 0.19 | [0.05, 0.27] | 0.16 | 0.06 [-0.05, 0.18] |

The link with the full variation score is positive in all 9 model and seed runs. Its signer-bootstrap interval stays above zero for each model, with or without Gunma. The interval sits below the point estimate, so the seed-averaged rho is somewhat inflated by averaging training noise away. With the dominant-hand-only variation score the intervals include zero for every model: the hypothesis is supported with the all-input score and not with the dominant-hand score. The effect is modest (rho 0.2 to 0.3 explains 4 to 10 percent of the rank variance). The variation scores include the held-out prefecture, as in v1.

## 6. Limitations

- Region is confounded with recording session and camera setup, and seat side affects signer distance more than region does. "Regional" effects may partly be setup effects. This is the main threat to RQ2 and RQ3.
- The Mantel test has 7 points. The Gunma loss cannot be assigned to setup or signing (section 4).
- The link intervals count the 100 words and the sampled signers as the only noise sources; models are small and trained on provisional crop rules.
- Still provisional: the 70% threshold, the 0.3 handedness cutoff, the hip-line assumption (1.0 shoulder widths) of the activity check, the sheet errors, Toyama items 67 and 71, and the licence for public release.
- Per-clip predictions and per-signer tables are per person and stay local.
