# Model results so far (seed 0)

Written for: the project team and advisor. All numbers come from `outputs/runs/*/metrics.json` (config, git commit and seed are stored there). Seeds 0 to 2 are done for the CV and LOPO runs (section 5); the tables in sections 1 to 3 are seed 0 unless stated. Treat differences under about 1 point as noise. Split rules: by signer, partners together, no leakage (tested). Data rule: crops kept when any hand is seen in 70% of frames (provisional).

## 1. RQ1 and RQ2: accuracy on unseen signers and unseen prefectures

Top-1 / top-5 in %, 100 words, chance 1 / 5.

| Model | Unseen signers, single split (1,997 clips, 20 signers) | 5-fold signer CV (all 12,016 clips) | LOPO, 7 held-out prefectures | Drop CV to LOPO (top-1) |
|---|---|---|---|---|
| GRU | 70.8 / 89.3 | 70.4 / 89.4 | 67.4 / 85.7 | 3.0 |
| Pose Transformer | 72.8 / 90.2 | 71.7 / 88.9 | 68.4 / 85.3 | 3.3 |
| DTW k-NN (all inputs) | 16.4 / 37.4 | not run | not run | |
| Sklearn soft baselines (notebook 07) | 11 to 25 / 27 to 53 | | | |

CV and LOPO test the same clips; only the training set differs (own prefecture present or held out).

Per held-out prefecture, top-1 in %, CV against LOPO (signers in brackets):

| Prefecture | GRU CV | GRU LOPO | Drop | Transformer CV | Transformer LOPO | Drop |
|---|---|---|---|---|---|---|
| Gunma (20) | 75.3 | 65.7 | 9.6 | 76.3 | 68.2 | 8.1 |
| Nara (20) | 72.9 | 70.4 | 2.5 | 74.9 | 72.8 | 2.1 |
| Nagasaki (16) | 62.4 | 60.5 | 1.8 | 62.8 | 62.2 | 0.6 |
| Fukuoka (16) | 68.5 | 65.4 | 3.1 | 69.5 | 67.5 | 1.9 |
| Ishikawa (14) | 67.3 | 65.4 | 1.9 | 68.6 | 66.3 | 2.3 |
| Toyama (15) | 71.2 | 72.8 | -1.6 | 73.1 | 72.6 | 0.5 |
| Ibaraki (20) | 72.2 | 70.3 | 2.0 | 73.8 | 68.0 | 5.8 |

Reading: an unseen prefecture costs about 3 points on average, but most of that is Gunma (8 to 10 points). Nagasaki is hardest in both settings (about 62%). Toyama has 15 signers because TY_14 is absent.

## 2. Ablation (GRU)

| Change | Split | Top-1 / top-5 | Baseline |
|---|---|---|---|
| Dominant hand only | single | 71.3 / 89.4 | 70.8 / 89.3 |
| Pose + dominant hand | single | 72.2 / 90.1 | 70.8 / 89.3 |
| No augmentation | single | 70.1 / 88.8 | 70.8 / 89.3 |
| Raw crop coordinates | 5-fold CV | 70.0 / 89.2 | 70.4 / 89.4 |
| Normalized and smoothed | 5-fold CV | 70.1 / 89.2 | 70.4 / 89.4 |

Reading: nothing differs by more than about 1 point, so within noise for one seed. The dominant hand carries essentially all the signal, as in the soft runs; the other hand and the pose add nothing measurable. Raw and normalized features perform the same, so shoulder normalization is not what makes the model work. Augmentation helps by at most 0.7 points.

## 3. RQ3 and the link

- DTW variation per word: 99 of 100 words significant against the label-permutation null, but the excess over the null is small (0.014 to 0.145). A null that permutes labels only among pairs of the same gender and age group gives the same ranking (rho 0.998).
- Pairwise signer distance (7,200 signer pairs, signer-bootstrap intervals): same prefecture lowers distance by 0.060 (95% CI -0.089 to -0.032); age gap per decade 0.001 (-0.009 to 0.011); same gender -0.012 (-0.032 to 0.004). Geography, not age. "Same prefecture" also means same recording setup, which cannot be separated here.
- Mantel test (7 capitals, exact permutation): Spearman r = 0.26, one-sided p = 0.155. No clear geographic gradient with 7 points.
- Link (variation score vs per-word accuracy drop, Spearman, 100 words): primary test is top-1, excess score, plain null.

| Model | Top-1 rho [95% CI] | p | Top-5 rho | p |
|---|---|---|---|---|
| GRU | 0.15 [-0.06, 0.35] | 0.15 | 0.21 | 0.034 |
| Transformer | 0.26 [0.07, 0.43] | 0.008 | 0.22 | 0.028 |

The sign is the one the hypothesis predicts, but the evidence is modest: one model is not significant, each word has about 120 clips, and the spread of per-word drops (sd 0.059) is close to sampling noise. Other variants (z-score, gender and age stratified null) agree in direction; they are not independent tests and are not corrected for multiple comparisons.

## 4. Caveats and next checks

- The ablation (section 2) is still one seed.
- Within-prefecture variation differs: Nagasaki signers are the most spread out among themselves (within-prefecture distance 1.09, Gunma 0.88), and landmark jitter differs by prefecture (notebook 06). Both can affect the variation scores.
- Models are small and trained on the provisional crop and handedness rules.
- Per-clip predictions (`predictions.csv`) are per signer and stay local. Only the aggregates in `outputs/figures/11_robustness_*.csv` may be shared.

## 5. Three seeds, signer bootstraps and the Gunma check

Code: `uv run python -m jslr.analysis.robustness`. Seeds 0, 1, 2; mean and sd over seeds, top-1 / top-5 in %.

| Model | CV top-1 | LOPO top-1 | Drop top-1 | CV top-5 | LOPO top-5 |
|---|---|---|---|---|---|
| GRU | 70.4 (sd 0.1) | 67.4 (0.05) | 3.0 (0.06) | 89.5 | 85.6 |
| Transformer | 71.8 (0.1) | 68.7 (0.3) | 3.1 (0.2) | 88.8 | 85.4 |

Seed noise on the pooled numbers is small (sd under 0.4), so the seed-0 numbers above are representative. The seed-0 reruns reproduced the earlier results exactly.

Drop CV to LOPO, seed-averaged predictions, 95% CI bootstrapped over signers (121 signers):

| Group (signers) | GRU drop [CI] | Transformer drop [CI] |
|---|---|---|
| All (121) | 3.0 [2.4, 3.7] | 3.1 [2.5, 3.7] |
| Gunma (20) | 9.3 [8.1, 10.6] | 8.0 [6.6, 9.3] |
| Fukuoka (16) | 2.9 [1.5, 4.1] | 2.3 [0.8, 3.7] |
| Nara (20) | 2.0 [1.3, 2.6] | 1.9 [0.8, 3.0] |
| Ishikawa (14) | 3.0 [1.4, 4.6] | 1.6 [0.3, 2.9] |
| Ibaraki (20) | 1.8 [0.8, 2.8] | 3.1 [1.7, 4.5] |
| Nagasaki (16) | 1.5 [0.2, 2.6] | 1.5 [0.1, 3.0] |
| Toyama (15) | -0.3 [-1.5, 0.8] | 2.2 [1.3, 3.2] |

An unseen prefecture costs a small but reliable amount in every prefecture except Toyama with the GRU. Gunma stands out in both models. The Toyama result depends on the model, so do not read it as a fixed property.

Link (variation score vs per-word drop, Spearman, 100 words, excess score, top-1):

| Model | Seed 0 | Seed 1 | Seed 2 | Mean of seeds, all | Mean of seeds, without Gunma |
|---|---|---|---|---|---|
| GRU | 0.15 | 0.31 | 0.38 | 0.31 (p 0.001) | 0.29 (p 0.004) |
| Transformer | 0.26 | 0.31 | 0.34 | 0.36 (p < 0.001) | 0.38 (p < 0.001) |

Reading: the positive link holds in all 6 model and seed runs (rho 0.15 to 0.38), and it does not depend on Gunma (dropping Gunma lowers the seed-averaged GRU rho by 0.03 and raises the Transformer rho by 0.01). The seed-0 GRU value was the low end. The p-values count only the 100 words as the sample and ignore signer sampling; the seed-averaged rho is also higher because averaging removes training noise from the drops. The variation scores come from all 7 prefectures, including the held-out one. Read this as moderate support for the hypothesis, not a large effect: the correlation explains roughly 10 percent of the rank variance.

Files: `outputs/runs/`, `outputs/figures/09_*` (variation, categories, dendrogram, Mantel, age) and `10_link_*`.
