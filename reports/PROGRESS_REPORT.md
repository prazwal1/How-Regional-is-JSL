# JSL Regional Variation: progress report

Prepared 2026-10-25, updated 2026-11-07 (sections 1, 2, 7 to 11; models rerun with the final data rules) for review with the advisor. Every number below comes from files in this repo, the outputs folder, or a command run during this report (marked "run now"). Where something is unknown or not done, it says so.

## 1. Snapshot

- Date: 2026-11-07. Git: phase commits on top of the initial commit (`git log`); every run's `metrics.json` records its commit and whether the tree was dirty.
- Week: week 3 of 5 by the calendar (start counted from 2026-10-22). Work is ahead: weeks 1 to 4 are done, the final model is fitted, the demo (week 5) is not started.
- Status: **on track**. All models were rerun on the final data rules: 11,856 crops, 121 signers (`reports/DATA_DECISIONS.md`). GRU, Transformer and Conformer have the signer split, 5-fold CV and LOPO (3 seeds); DTW k-NN has all three at seed 0. The final model (Conformer, all crops) is saved under `outputs/final_model/` with a load-and-predict test.
- Main results (section 7, `reports/MODEL_RESULTS.md`): unseen signers 71 to 75% top-1 (chance 1%); an unseen prefecture costs 2.6 to 3.8 points, mostly Gunma (7 to 9 points, not explained by the setup variables we checked); the link between per-word variation and accuracy drop is positive in all 9 model and seed runs (Spearman 0.15 to 0.39) and its signer-bootstrap interval excludes zero for each model, but not when the variation score uses the dominant hand only.
- Biggest scientific risks: region is confounded with recording session and seat side; variation scores are small (excess 0.017 to 0.150); the Mantel test has 7 points. No blocker stops work.

## 2. Plan vs actual

| Step | Status | Evidence | Notes |
|---|---|---|---|
| W1.1 Day 1 checks: Lex folder naming, crop on both layouts, run their step 3 on 5 clips with debug images | done, with deviations | `notebooks/02_lex_inventory.ipynb`, `03_hand_detection_dry_run.ipynb`, `04_pipeline_test.ipynb`; `outputs/debug/*.jpg` | Naming confirmed (per item files). Their step 3 was run unmodified on 9 clips (18 crops), without person mask (`ultralytics` not installed). Only one layout exists for per-item clips, so "both layouts" was not applicable. Debug JPGs are four peak frames, not mask images |
| W1.2 `lex_index.py` and `clip_index.csv` | done, acceptance met | `src/jslr/data/lex_index.py`, `outputs/index/clip_index.csv`, `tests/test_lex_index.py` | 12,192 rows = 2 x 6,096 item files. The 4 Nara gaps are absent (checked now). 0 missing values in handedness, age band, gender. Columns include the ones their step 3 needs plus `item_id, word, category, prefecture, pair_id` |
| W1.3 Store 21 points per hand, version field | done, acceptance met | `FORMAT_VERSION = 2` in `src/jslr/data/extract.py`; `tests/test_extract.py` line 100 asserts `(t, 21, 3)` | Test passes (59 of 59 tests passed, run now) |
| W1.4 Run extraction for all prefectures | done | `outputs/logs/extract_log_last_run.json`: 12,192 ok, 0 failed, 33,359 s, 8 workers, stride 2; npz files per prefecture counted now: GM 2000, NR 1992, NS 1600, FO 1600, IS 1400, TY 1600, IK 2000 | Own extractor, not their step 3 (section 8) |
| W1.5 QC, 70% rule, exclusion list, drop rate per prefecture | done | `outputs/qc/*.txt`, `outputs/qc/crop_qc.csv`, `outputs/figures/06_exclusion_rate_by_prefecture.csv` | Three versions of the rule written; rule choice is provisional (section 8). Acceptance met |
| W1.6 EDA notebook | done | `notebooks/02_lex_inventory.ipynb`, `06_extraction_qc.ipynb`, figures `02_*`, `03_*`, `06_*` | Clips per prefecture, durations, detection rates present |
| W2.1 `features.py`: normalize, resample to T=64, raw variant | done | `src/jslr/data/features.py`, `dataset.py` (`VARIANTS`: norm, norm_smooth, raw), `tests/test_features.py` | Feature array 98 values per frame (pose + both hands). Yaw off by default (section 8) |
| W2.2 `splits.py` signer-independent and LOPO, leakage test | done | `src/jslr/data/splits.py`, `tests/test_splits.py` (7 tests) | Pairs kept together, `check_no_leakage` checks signer and pair |
| W2.3 DTW + k-NN baseline | done (signer split, CV, LOPO at seed 0) | `src/jslr/models/dtw_knn.py` (numba, Sakoe-Chiba band) | 16.5 / 37.6 on unseen signers; CV 15.1, LOPO 14.7 (seed 0) |
| W2.4 GRU baseline, `metrics.json` with config and git hash | done, acceptance met | `models/gru.py`, `train.py`, `evaluate.py`, `outputs/runs/*/metrics.json` | 70.8 / 89.3 on unseen signers, seed 0 |
| W3.1 Pose Transformer, augmentation | done | `models/transformer.py`, `models/augment.py` | 72.8 / 90.2 on unseen signers, seed 0. No horizontal flip |
| W3.2 Conformer | done | `models/conformer.py`, `configs/conformer.yaml`, `tests/test_models.py` | 74.6 / 89.9 on unseen signers; best model. 64 frames, not 100 |
| W3.3 7 LOPO folds per model, 3 seeds | done for GRU, Transformer and Conformer (final rules) | `outputs/runs/*lopo_all_s{0,1,2}`, per-word CSV per run | Also 5-fold signer CV, so the per-word drop compares the same clips |
| W3.4 Raw vs normalized ablation | done, GRU, one seed | `outputs/runs/*gru-abl-*` | No change exceeds about 1 point (section 7) |
| W4.1 `variation.py` DTW per word | done | `src/jslr/analysis/variation.py`, `outputs/figures/09_variation_by_word.*` | DTW, permutation null, optional gender and age stratified null |
| W4.2 `cluster.py` | done | `09_prefecture_dendrogram.*` | |
| W4.3 `mantel.py` | done, coordinates from GSI | `09_mantel.*` | Prefectural government office coordinates from the GSI address search (queried 2026-11-06), recorded in the code; 7 points, low power |
| W4.4 Age bands | done | `analysis/age.py`, `09_age_bands.csv`, `09_age_vs_geography.csv` | Cells under 5 signers flagged |
| W4.5 Categories | done | `09_variation_by_category.*` | |
| W4.6 `link.py` | done | `analysis/link.py`, `report_link.py`, `robustness.py`, `10_link_*`, `11_*` | Drop = CV accuracy minus LOPO accuracy on the same clips |
| W5.1 Gradio demo | not started | `demo/` holds only `.gitkeep` | Final model is saved (`outputs/final_model/`); needs `gradio` (not installed, ask before installing) |
| W5.2 README with reproduction steps | done, to be kept current | `README.md` | Reproduction table, privacy, credits |

## 3. Data facts verified

Checked now on `E:\JSL\JSL-Lexicon_video` and `outputs/index/clip_index.csv`.

**Layout and naming.**
- Folders: `JSL-Lexicon_video/<NN_Prefecture>/<PAIR>/<PAIR>_Lex_<NNN>.mp4`, for example `01_Gunma/GM_01-02/GM_01-02_Lex_001.mp4`. Pair ids use a hyphen (`NR_01-02`).
- One file per item and per pair, both signers side by side in one frame, with a caption banner at the top. Each pair folder also sits beside an `undivided/` folder with 61 composite files (`GM_01-02_Lex.mp4` style), which we do not use.
- Total mp4 files in the tree: 6,157 = 6,096 item files + 61 undivided.

**Counts per prefecture.**

| Prefecture | Pairs | Expected files | Found | Signers in index | Crops |
|---|---|---|---|---|---|
| GM | 10 | 1000 | 1000 | 20 | 2000 |
| NR | 10 | 1000 | 996 | 20 | 1992 |
| NS | 8 | 800 | 800 | 16 | 1600 |
| FO | 8 | 800 | 800 | 16 | 1600 |
| IS | 7 | 700 | 700 | 14 | 1400 |
| TY | 8 | 800 | 800 | 16 | 1600 |
| IK | 10 | 1000 | 1000 | 20 | 2000 |
| Total | 61 | 6100 | 6096 | 122 | 12192 |

**Missing items** (match the manual): NR_01-02 items 67, 69, 75 and NR_09-10 item 87. All absent from the index.

**ffprobe, item 016 of the first pair in each prefecture** (run now): all seven are 768x432, 60/1 fps, h264 (frames: GM 388, NR 385, NS 911, FO 587, IS 193, TY 251, IK 218). From the earlier full inventory (`outputs/cache/lex_clips.csv`, 6,096 rows): 6,095 clips are 768x432; one is 1280x720 (`NS_15-16_Lex_013`); 2 clips have fps under 50 (both TY, see section 6).

**Composite layouts seen.** One for per-item clips (768x432, banner on top, left and right signer halves). The manual's "two layouts" were not found among per-item clips. The undivided composites were only looked at through one frame (`outputs/debug/undivided_frame_IS_01-02.jpg`); a full layout comparison of those was not done.

**Disagreements with CLAUDE.md section 4. CLAUDE.md has not been updated for any of them**: `CLAUDE.md` is byte-identical to `E:\JSL\Claude.md` (compared now).

| CLAUDE.md says | Data says |
|---|---|
| Video 1280x720 at 59.94p, 3-camera composite, crop upper panel at 0.465 | Per-item clips are 768x432 at about 60 fps with both signers in one frame; crop is below the banner (44/432 of height), left and right halves. One clip is 1280x720 |
| Two composite layouts (Figure 2) | One layout among per-item clips |
| Item files named `NR_01_02_Lex_067.mp4` (unverified) | `NR_01-02_Lex_067.mp4`, hyphen. One odd name: `GM_05-06_Lex_0100.mp4` (four digits) |
| Folder `JSL-Dialogue_video/` | Lex is in `JSL-Lexicon_video/`; the dialogue video folder is separate |
| 122 signers | 122 listed, but TY_14 never appears in any Lex clip (empty chair), so 121 have data |
| Reused repo `signers.csv` for ages | Wrong or swapped ages for FO_01/02, FO_05/06, NS_05 to NS_08, TY_13/14; we use the manual (`configs/signers.csv`). From `notebooks/06` and project notes, not re-verified now |
| Handedness from the sheet | Data disagrees for IS_14, IS_08, IK_10, GM_14 (notebook 06) |
| Lex has no annotation | Confirmed. Labels come from file names |
| Seating: odd id on the right | Confirmed in the index (FO_01 right, FO_02 left) |

## 4. Pipeline status

| Stage | Implemented | Tested | Run on |
|---|---|---|---|
| Lex index (`lex_index.py`) | yes | `test_lex_index.py`, 8 tests | all 6,096 files, 12,192 crops |
| Crop (in `extract.py`, `crop_signer`) | yes, on the fly from the per-item clip | `test_extract.py` asserts crop shape (388, 384, 3) | all 12,192 crops |
| Partner mask (YOLOv8-seg) | **no, deliberately skipped**; `ultralytics` is not installed | no | none |
| Landmarks, 21 hand points with z, format v2 | yes | `test_extract.py` (9 tests: shape, version, resume) | 12,192 of 12,192 |
| Normalization (shoulder, handedness mirroring; yaw optional) | yes (`features.py`) | `test_features.py`, 10 tests | 12,016 clips in the cached feature array, shape (12016, 64, 98) (checked now) |
| QC (`qc.py`) and exclusion rules (`dataset.py`) | yes | indirectly in `test_features.py`, `test_dataset.py`; no dedicated QC test file | all crops |
| Features and splits | yes | `test_dataset.py`, `test_splits.py` (signer, LOPO, k-fold; no signer or pair in two splits) | all runs |
| Models and training (`train.py`, `evaluate.py`, `models/`) | yes | `test_models.py` | 32 finished run folders |
| Partner intrusion check (`qc_intrusion.py`) | yes | `test_qc_intrusion.py` | all crops; decision: skip YOLO (`reports/INTRUSION_CHECK.md`) |
| Variation, cluster, Mantel, age, link (`analysis/`) | yes | `test_analysis.py` | all words and signers |

**Extraction progress** (from `outputs/logs/extract_log.csv`, all `ok`): 12,192 of 12,192 crops done, 0 failed, so remaining time is none.

| Prefecture | Crops done / total | Mean seconds per crop (one worker) |
|---|---|---|
| GM | 2000 / 2000 | 29.3 |
| NR | 1992 / 1992 | 19.7 |
| NS | 1600 / 1600 | 29.1 |
| FO | 1600 / 1600 | 19.0 |
| IS | 1400 / 1400 | 24.1 |
| TY | 1600 / 1600 | 16.8 |
| IK | 2000 / 2000 | 15.7 |

Whole run: 33,359 s (9.27 h) wall time on 8 workers at stride 2, which is 2.74 s wall per crop (5.47 s per item file) and 1,316 crops per hour. Mean per-crop worker time over all crops is 21.9 s. Tests (as of 2026-11-06): 83 passed in 59 s, `ruff check` clean.

## 5. Quality and QC results

Over 12,092 crops with a signer present (the 100 TY_14 crops removed). Dominant hand uses the annotation sheet's handedness. "Other hand" is the opposite hand. Below-70% counts are crops that would be dropped under each version of the rule.

| Prefecture | Crops | Dominant hand seen (mean) | Other hand seen (mean) | Below 70%, sheet dominant | Below 70%, data dominant | Below 70%, any hand | Drop rate (sheet / data / any hand) |
|---|---|---|---|---|---|---|---|
| GM | 2000 | 95.2% | 95.7% | 94 | 24 | 16 | 4.7% / 1.2% / 0.8% |
| NR | 1992 | 97.4% | 95.9% | 15 | 14 | 1 | 0.75% / 0.7% / 0.05% |
| NS | 1600 | 95.7% | 92.2% | 43 | 42 | 27 | 2.69% / 2.62% / 1.69% |
| FO | 1600 | 96.9% | 95.7% | 44 | 44 | 9 | 2.75% / 2.75% / 0.56% |
| IS | 1400 | 97.3% | 92.4% | 25 | 22 | 13 | 1.79% / 1.57% / 0.93% |
| TY | 1500 | 94.9% | 96.0% | 41 | 23 | 6 | 2.73% / 1.53% / 0.4% |
| IK | 2000 | 95.8% | 97.2% | 37 | 40 | 4 | 1.85% / 2.0% / 0.2% |
| All | 12092 | n/a | n/a | 299 | 209 | 76 | 2.47% / 1.73% / 0.63% |

Exclusion list sizes (lines in each file, counted now): `excluded_sheet_dominant70.txt` 299 (the plan's rule), `excluded_data_dominant70.txt` 209, `excluded_best_hand70.txt` 76, `absent_signer_crops.txt` 100 (TY_14, always dropped).

The provisional default (`DEFAULT_RULE = "any_hand"` in `dataset.py`) keeps crops with at least one hand seen in 70% of frames. This differs from the plan's wording (dominant hand). Dominant-hand means are an average over crops, so a few bad crops pull a prefecture down; per-signer concentration (NS_10 27 crops, GM_13 15, IS_07 13) is in notebook 06.

Landmark noise differs by prefecture: median signer jitter 0.054 (Ishikawa) and 0.062 (Gunma) up to 0.099 (Toyama), about 1.8x, Kruskal-Wallis p about 1e-7; hand size does not differ (p = 0.2). These are notebook 06 values (not recomputed now).

## 6. Toyama crop failures (root cause)

**Conclusion: a video problem for two clips, plus a signer who is absent. Not a crop problem and not a masking problem.** No code fix is needed or possible.

| Clip | ffprobe | Decoded frames now | Finding |
|---|---|---|---|
| TY_11-12_Lex_016 (working reference) | 768x432, 60 fps, 200 frames, 3.345 s, 288,047 bytes | mean pixel 78.7, std 49.6 | Normal. Detection 100% on both sides (`extract_log.csv`) |
| TY_11-12_Lex_067 (both sides) | 768x432, 30 fps, 72 frames, 2.457 s, **4,024 bytes** | mean 0.0, std 0.0 for every pixel in every frame | **Source video is entirely black.** Both crops: pose 0%, hands 0% |
| TY_11-12_Lex_071 (both sides) | 768x432, 30 fps, 53 frames, 1.789 s, **3,675 bytes** | mean 0.0, std 0.0 | **Entirely black**, same finding |
| TY_13-14_Lex_071, left crop | 768x432, 60 fps, 72 frames, 1.227 s, 98,608 bytes | mean 91.8, std 50.7 | Normal video. Left crop is the empty chair (**TY_14 is absent**); right crop (TY_13) detected 100% |
| TY_13-14_Lex_023, left crop | 768x432, 60 fps, 69 frames, 1.177 s, 108,332 bytes | mean 91.3, std 50.3 | Same: empty chair in the left crop, right crop (TY_13) hands 100% / 88.6%. Checked by eye on one frame |

- Crop box: the same fixed crop (below the 44/432 banner, left and right halves) is used for every clip, and it works on the reference clip and on the TY_13 crops, so the crop code is not the cause.
- YOLO masks: not used in our extraction (not installed), so masking cannot be the cause. No YOLO mask debug images exist for these clips, and I did not generate any because the pixel statistics are conclusive.
- Frame counts agree with stride 2: 72 to 36, 53 to 27, 69 to 35 landmark frames.
- Correction to a repo note: notebook 05 calls the two TY_11-12 clips "near-static, low-fps". They are fully black (the 30 fps rate and 4 KB size are consistent with a blank encode).
- Fix status: none possible from our side. All three exclusion rules already drop the four black crops. The TY_14 crops are in `absent_signer_crops.txt`. Suggest asking Prof. Bono for replacement files for TY_11-12 items 67 and 71.

**Scan of all 12,192 extracted crops for 0% detection** (`outputs/cache/crop_stats.csv`, left and right hand both 0): 104 crops. These are the 100 TY_14 crops (all absent-signer) and the 4 black crops above (TY_11-12 items 67 and 71, both sides). **No other crop has 0% detection.** Only 4 present-signer crops have best-hand detection under 5%, and they are the same four.

## 7. Results so far

Full tables are in `reports/MODEL_RESULTS.md` (v1 against final in its section 1). Splits are by signer with partners together (tested). Rule: crops kept when the dominant hand is seen in 70% of frames. Top-1 / top-5 in %, 100 words, chance 1 / 5.

**RQ1 and RQ2** (neural models: mean over seeds 0 to 2; single split and DTW: seed 0):

| Model | Unseen signers (1,964 clips, 20 signers) | 5-fold signer CV (11,856 clips) | LOPO, 7 prefectures | Drop CV to LOPO, top-1 |
|---|---|---|---|---|
| DTW k-NN | 16.5 / 37.6 | 15.1 / 36.1 | 14.7 / 34.3 | 0.4 |
| GRU | 70.9 / 90.3 | 70.2 / 89.4 | 67.1 / 86.0 | 3.1 |
| Pose Transformer | 73.3 / 89.8 | 71.5 / 88.7 | 68.9 / 85.4 | 2.6 |
| Conformer | 74.6 / 89.9 | 73.2 / 89.4 | 69.4 / 85.8 | 3.8 |

Seed sd is at most 0.6 points. Drop with 95% CI over 121 signers: GRU 3.1 [2.4, 3.8], Transformer 2.6 [2.0, 3.3], Conformer 3.8 [3.1, 4.5]. Gunma loses 9.5, 7.1 and 9.4 points; every other prefecture loses 0 to 5.5, and the order changes between models. Figure: `11_robustness_drop.png`.

**Gunma**: shoulder width, hand size and jitter are not outliers; clip duration (6.4 s) and idle time after the sign (3.0 s) are. Trimming idle time, standardizing per signer and switching the data rule leave the Gunma drop at 7.6 to 8.2 points. Conclusion: cannot separate setup from signing; the variables we measured do not explain it. The loss is only weakly concentrated on high-variation words (rho 0.11 to 0.16, not significant). Files: `12_*`, `14_*`.

**RQ3** (`outputs/figures/09_*`, `13_*`):
- 100 of 100 words are significant against the permutation null; excess 0.017 to 0.150. A null permuted within gender and age group gives the same ranking (rho 0.999). The dominant-hand-only score correlates 0.84 with the full score.
- Same prefecture lowers signer pair distance by 0.060 [-0.089, -0.032] (7,200 pairs). With a same-seat term it stays 0.060 (same seat lowers it by 0.173); with a landmark-jitter gap term it is 0.051 [-0.080, -0.024]. Age gap and gender have no clear effect. Region and recording setup cannot be separated.
- Mantel test against prefectural government offices: r = 0.257, one-sided p = 0.154 (7 prefectures, exact). Low power: a null result is weak evidence.

**The hypothesis** (variation against per-word drop), Spearman, 100 words, mean of 3 seeds:

| Model | Full variation score [signer-bootstrap CI] | Without Gunma | Dominant-hand score [CI] |
|---|---|---|---|
| GRU | 0.23 [0.06, 0.29] | 0.21 | 0.03 [-0.10, 0.16] |
| Transformer | 0.31 [0.11, 0.34] | 0.31 | 0.14 [-0.03, 0.23] |
| Conformer | 0.19 [0.05, 0.27] | 0.16 | 0.06 [-0.05, 0.18] |

Supported with the full score (positive in all 9 runs, interval above zero, not driven by Gunma), modest in size (4 to 10% of rank variance), and not supported with the dominant-hand score. Files: `11_link_*_3seeds.png`, `13_link_signer_bootstrap.csv`.

**v1 against final**: crops 12,016 to 11,856; headline accuracies within about 0.5 points; link rho 0.31 / 0.36 to 0.23 / 0.31 (GRU / Transformer); Mantel and region effects unchanged. No earlier conclusion changed.

## 8. Deviations and decisions

| Deviation from CLAUDE.md | Why |
|---|---|
| Own extractor (`src/jslr/data/extract.py`) instead of their step 2 and 3 | Their steps need parsed ELAN files and pre-cut half videos. Ours crops on the fly, stores 21 points with z, format v2, stride 2 (about 30 fps). Their step 3 was still run unmodified on 18 crops for comparison (notebook 04) |
| No partner mask (YOLO) | Half crops already separate signers; `ultralytics` not installed. The intrusion check (`reports/INTRUSION_CHECK.md`) found flagged frames come from the signer's own body or arm, so the decision was to skip YOLO (Case A) |
| Yaw correction off by default | Estimated yaw about 20 degrees median on front-on Lex views, a likely wrong 6.7% stretch (hypothesis, not proven). Kept as a possible ablation |
| Exclusion rule `data_dominant` (dominant hand in 70% of frames) is the default; `any_hand` kept as sensitivity | Final in `reports/DATA_DECISIONS.md`. Artifact crop and 6 idle crops dropped under every rule. Activity check uses the more active hand, not the dominant hand only (deviation explained there) |
| Handedness: data-driven where the score magnitude is at least 0.3, else sheet | Sheet disagrees with data for 4 signers (IS_14, IS_08, IK_10, GM_14) |
| Signer metadata from the manual (`configs/signers.csv`), not the repo's `signers.csv` | The repo's ages are wrong for several signers |
| `third_party/` is a plain pinned copy, not a submodule | Shallow clone with `.git` removed; see `PINNED.md` |
| Landmark set, stride, 15% border padding, contrast 1.15, brightness +8 | Pipeline's preprocessing kept |
| Dependencies via `uv` | User preference |
| Conformer uses 64 frames and 100 classes | Same input as our other models; Skobov and Bono used 100 frames and 27 classes, so not directly comparable |
| DTW k-NN: signer split, CV and LOPO at seed 0 only | It reaches 15 to 17%; seeds do not apply to a deterministic method |
| Per-word drop = 5-fold CV accuracy minus LOPO accuracy on the same clips | Compares like with like: only the training set differs |
| Per-clip `predictions.csv` saved per run, local only | Needed for signer bootstraps and the Gunma check; they are per signer and are never shared |

**Versions** (run now with `uv pip list` and `uv run python --version`): Python 3.11.13; mediapipe 0.10.21 (pinned in `pyproject.toml`); torch 2.11.0+cu128 and torchaudio 2.11.0+cu128; numpy 1.26.4; pandas 2.3.3; scikit-learn 1.7.2; tslearn 0.10.0; numba 0.68.0; opencv-contrib-python 4.11.0.86. **ultralytics: not installed.** GPU: `torch.cuda.is_available()` is True, device NVIDIA GeForce RTX 3060 Laptop GPU (checked now).

**Pinned commit of `third_party/nii-jsl-corpus-pipelines`**: `619e6798fbae414f9d699894ac31a0b8a2707ad2` (2026-10-05, "README: add signing-space illustrations"), MIT licence at `signing-space-analysis-pipeline/LICENSE`, fetched 2026-10-23 (from `PINNED.md`).

## 9. Risks and open questions

| ID | Risk | Status now |
|---|---|---|
| R1 | Lex not split per item | Closed. Per-item files exist for all 7 prefectures |
| R2 | Two composite layouts break the crop | Closed for per-item clips (one layout, one 1280x720 clip handled) |
| R3 | Poor hand detection | Mostly closed: 0.6% to 2.5% of crops dropped. Other hand is weaker (92% in IS and NS). Hands are only about 35 px wide, so handshape is noisy; 2x upscaling did not help |
| R4 | Low top-1 on 100 classes | Reduced. Neural models reach 71 to 73% top-1 and 89 to 90% top-5 on unseen signers |
| R5 | Extraction slower than expected | Closed. Done in 9.3 h |
| R6 | Repo code breaks on new MediaPipe | Closed. mediapipe pinned to 0.10.21 |
| N1 | TY_14 has no Lex recording | Known. Toyama has 15 usable signers, and TY_13-14 clips are single-signer |
| N2 | Two black source clips (TY_11-12 items 67, 71) | Known, excluded. Replacement files to request |
| N3 | Landmark jitter differs by prefecture (1.8x) and could look like regional variation | Open. Must be controlled in RQ3 |
| N4 | Variation score is a small offset, not a large word-specific effect | Partly addressed with DTW, the permutation null and a gender and age stratified null. Excess is still only 0.014 to 0.145. Setup is not separable from prefecture |
| N5 | Sheet metadata errors (ages, handedness) | Workaround in place; not yet reported to the corpus maintainers |
| N6 | Exclusion and handedness rules not yet agreed by the team | Final in `reports/DATA_DECISIONS.md`; team to confirm |
| N7 | CLAUDE.md section 4 out of date | Closed 2026-11-06 (marked update). CLAUDE.md is git-ignored on Windows (`Claude.md` in `.gitignore`) |
| N8 | Uncommitted work | Phase commits made on request; nothing pushed |
| N9 | Per-signer derived files in the review bundle | Flagged: see section 11 |
| N10 | Link evidence is moderate | Signer-bootstrap intervals added; positive for the full score, not for the dominant-hand score |
| N11 | Mantel coordinates | Closed: GSI coordinates. Power remains low with 7 points |
| N12 | Models trained on provisional rules | Closed: rerun on the final rules |
| N13 | Region confounded with recording session and seat; Gunma drop unexplained | Open. Cannot be fixed with this corpus; ask Prof. Bono about session records |

Open questions to Prof. Bono (CLAUDE.md section 12): all five remain unanswered in the repo. Q1 is answered by the data (per item, all prefectures). Q2 to Q4 (27 class overlap, public demo permission, known local signs) and the licence question have no recorded answer. Q5 (data root, GPU) is answered by `configs/paths.yaml`.

## 10. Next steps

Estimates are planning guesses, not measurements.

| # | Task | Owner | Estimate |
|---|---|---|---|
| 1 | Confirm the data rules; send Prof. Bono the data issues (TY_14, two black clips, sheet errors) and questions (licence, public demo, local signs, recording session records for Gunma) | [name] | 0.5 day |
| 2 | Gradio demo using `outputs/final_model/` (averaged skeletons only; `gradio` must be installed) | [name] | 3 days |
| 3 | Final report text and slides from the scripts' figures (dark versions exist for the regenerated figures) | [name] | 3 days |

## 11. Files for review

Paths relative to the repo root. All are also in `reports/progress_bundle.zip` except where stated.

**QC and index**
- `outputs/qc/crop_qc.csv` (per crop; keyed by signer, see privacy note), `outputs/qc/excluded_best_hand70.txt`, `excluded_data_dominant70.txt`, `excluded_sheet_dominant70.txt`, `absent_signer_crops.txt`
- `outputs/qc/handedness_data_vs_sheet.csv` (per signer), `outputs/qc/lex_flagged_clips.csv`, `outputs/qc/softrun_variation_scores.csv`
- `outputs/logs/extract_log.csv`, `extract_log_last_run.json`
- `outputs/index/clip_index.csv` (bundle has only the header and first 20 rows)

**Figures (PNG, each with a CSV of the same name)**
- Corpus and EDA: `outputs/figures/01_*`, `02_clips_per_prefecture`, `02_duration_*`
- Detection and QC: `03_hand_detection_by_prefecture`, `05_pilot_detection_by_prefecture`, `06_exclusion_rate_by_prefecture`, `06_noise_and_hand_size_by_prefecture`, `06_handedness_data_vs_sheet`
- Soft runs: `07_softrun_a_baselines`, `07_softrun_b_ablation`, `07_softrun_c_lopo`, `07_softrun_d_variation`, `07_softrun_d_link`, `07_mean_wrist_paths`

**Modeling and analysis (added 2026-11-06)**
- `reports/MODEL_RESULTS.md`, `reports/DATA_DECISIONS.md`, `reports/INTRUSION_CHECK.md` (`MODEL_RESULTS_v1.md` is the earlier version)
- Aggregate figures and CSVs: `outputs/figures/08_intrusion_*`, `09_*`, `10_link_*`, `11_*`, `12_*`, `13_*`, `14_*`
- Run metrics: `metrics.json`, `per_word.csv` and `config.yaml` per run under `outputs/runs/` (`per_word.csv` is per word, not per signer)

**Not in the bundle**
- `outputs/debug/*.jpg` and the frames I extracted to check Toyama (they are corpus video frames).
- `predictions.csv` in every run folder (per signer and per clip), contact sheets under `outputs/debug/intrusion/`, and `outputs/qc/intrusion_per_crop.csv` and `intrusion_summary.csv` (both hold per-signer rows).
- Landmarks (`outputs/landmarks/`), feature caches (`outputs/cache/*.npz`), raw video.
- `outputs/figures.zip` (an older bundle from 2026-10-23, untouched).

**Privacy note (CLAUDE.md section 9).** `crop_qc.csv`, `extract_log.csv`, `handedness_data_vs_sheet.csv` and the figure CSVs include signer ids with per-signer statistics (detection rates, handedness, jitter). They are not landmarks or video, and you asked for all QC CSVs, so they are included. Please confirm before the zip leaves your machine.

Notebooks with the supporting analysis: `notebooks/02_lex_inventory.ipynb`, `04_pipeline_test.ipynb`, `05_extraction_pilot.ipynb`, `06_extraction_qc.ipynb`, `07_soft_runs.ipynb`.
