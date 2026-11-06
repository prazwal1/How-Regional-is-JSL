# Partner-intrusion check

Written for: the project team and advisor, to decide whether YOLO partner masking is needed. Run 2026-10-26 on the existing landmarks (no re-extraction).

## Decision

**Case A: skip YOLO masking; document "checked, not needed".** Two points need the numbers below: one signer (IS_12) is far above the rest, and right-seat crops flag more often than left-seat crops. The contact sheets show neither is the partner.

| Criterion | Result | Met |
|---|---|---|
| Any-flag rate under about 1% of frames | 0.106% of 1,966,267 frames (2,089 frames) | yes |
| No meaningful seat difference | left 0.103%, right 0.110% pooled; per signer, right is higher (see section 4) but both are about 0.1% or less | yes, with caveat |
| Similar to the TY_13 no-partner baseline | TY_13: 0 of 6,901 frames. Too small to test (one signer) | not testable |
| Flags concentrated (case B) | IS_12 holds 679 of 2,089 flagged frames (32%); pair IS_11-12 is the only pair above 1% (2.2%) | yes, but not partner related |

Contact sheets support A: in all 16 frames the crop contains one person, and the flagged frames come from the signer's own body (section 7).

## 1. Method

Data: `outputs/landmarks/` (format v2). One npz holds `pose` (T, 7, 4), `left_hand` and `right_hand` (T, 21, 3), per-hand source codes (observed, interpolated, missing), `frame_idx`, `crop_w`, `crop_h`. Only observed hand frames are used for hand flags.

Coordinates: x and y are normalised to the unpadded crop. The crop covers 0 to 1 (384 x 388 px for 768 x 432 video). The 15% border padding that MediaPipe saw is outside that range (values below 0 and above 1); a hand in the padding counts as past the edge. Distances are computed in pixels (x times crop_w, y times crop_h) and divided by the clip's median shoulder width (about 94 px, range 68 to 171).

Crops: 12,088 = 12,192 minus the 100 absent-signer (TY_14) crops and the 4 black-video crops. 121 signers, 61 pairs. Handedness for the seat x handedness table is the resolved one (data-driven where clear), as in `dataset.py`.

| Flag | Rule (per processed frame, about 30 fps) |
|---|---|
| wrist_mismatch | a detected hand's wrist (hand point 0) is more than 0.5 shoulder widths from the matching pose wrist |
| body_jump | shoulder midpoint moves more than 0.5 widths from the previous frame, or shoulder width changes by more than 30% |
| inner_edge | any observed hand keypoint within 5% of crop width of the inner edge (right edge for left-seat crops, left edge for right-seat crops) |
| any | any of the three |

Rates are flagged frames divided by all frames, pooled over crops (frame weighted). Code: `src/jslr/data/qc_intrusion.py`; tests: `tests/test_qc_intrusion.py` (clean sequence, jump, inner edge, wrist mismatch, thresholds, status change).

## 2. Are the thresholds in a sensible place?

Figure: `outputs/figures/08_intrusion_metric_distributions.png` (and `.csv`). Percentiles over all frames:

| Metric | median | p99 | p99.9 | max | Threshold | Reading |
|---|---|---|---|---|---|---|
| wrist to pose wrist (widths) | 0.052 | 0.219 | 0.451 | 0.742 | 0.5 | In the sparse tail, above p99.9. The tail is continuous with a shoulder at 0.3 to 0.5 (hands overlapping the body); nothing near 3 to 4 widths, which is what a hand on the partner would give (crop width / shoulder width is about 4) |
| shoulder move (widths) | 0.001 | 0.015 | 0.027 | 0.467 | 0.5 | Threshold is about 18 times the p99.9 and far below a person switch (about 4 widths). Insensitive by design |
| shoulder width change | 0.001 | 0.018 | 0.033 | 1.74 | 30% | Same; only about 10 frames are flagged |
| inner margin (share of width), left seat | 0.452 | | p0.1 = 0.152 | min -0.026 | 5% | Threshold is below p0.1 |
| inner margin, right seat | 0.449 | | p0.1 = 0.105 | min -0.069 | 5% | Right-seat tail is heavier |

The thresholds are in sensible places: far above normal variation, far below what a person switch would produce. The sensitivity runs below show the results do not hinge on them.

## 3. Flag rates

Percent of frames flagged (pooled), and the share of crops with at least one flagged frame.

| Group | Crops | Signers | Frames | wrist | jump | inner edge | any | Crops with a flag |
|---|---|---|---|---|---|---|---|---|
| Overall | 12088 | 121 | 1,966,267 | 0.085 | 0.001 | 0.021 | 0.106 | 2.9% |
| Left seat | 5994 | 60 | 979,683 | 0.091 | 0.000 | 0.012 | 0.103 | 2.0% |
| Right seat | 6094 | 61 | 986,584 | 0.079 | 0.001 | 0.030 | 0.110 | 3.8% |
| **No-partner baseline (TY_13, right seat)** | 100 | 1 | 6,901 | 0 | 0 | 0 | 0 | 0% |
| Right seat excluding TY_13 | 5994 | 60 | 979,683 | 0.080 | 0.001 | 0.030 | 0.111 | 3.9% |
| FO | 1600 | 16 | 224,720 | 0.049 | 0.000 | 0.029 | 0.078 | 2.7% |
| GM | 2000 | 20 | 432,998 | 0.043 | 0.000 | 0.021 | 0.063 | 2.2% |
| IK | 2000 | 20 | 230,842 | 0.072 | 0.000 | 0.009 | 0.081 | 3.3% |
| IS | 1400 | 14 | 249,668 | 0.313 | 0.000 | 0.007 | 0.320 | 3.2% |
| NR | 1992 | 20 | 288,422 | 0.043 | 0.003 | 0.034 | 0.081 | 2.5% |
| NS | 1600 | 16 | 344,100 | 0.022 | 0.000 | 0.035 | 0.057 | 3.0% |
| TY | 1496 | 15 | 195,517 | 0.115 | 0.000 | 0.000 | 0.115 | 3.7% |
| Seat left, left-handed | 300 | 3 | 55,152 | 0.094 | 0 | 0 | 0.094 | 5.7% |
| Seat left, right-handed | 5694 | 57 | 924,531 | 0.090 | 0 | 0.013 | 0.103 | 1.8% |
| Seat right, left-handed | 300 | 3 | 64,760 | 0.020 | 0 | 0.082 | 0.102 | 2.3% |
| Seat right, right-handed | 5794 | 58 | 921,824 | 0.083 | 0.001 | 0.026 | 0.110 | 3.9% |

Prefecture by seat (any flag, %): FO 0.049 / 0.108, GM 0.029 / 0.097, IK 0.026 / 0.136, IS 0.549 / 0.091, NR 0.040 / 0.123, NS 0.028 / 0.085, TY 0.071 / 0.155 (left seat / right seat). Right is higher in six of seven prefectures; Ishikawa reverses because of IS_12 (left seat). The full table is in `outputs/qc/intrusion_summary.csv` (`table = rates`). The seat figure is `outputs/figures/08_intrusion_by_seat.png` (CI over signers, no ids).

Toyama has no inner-edge flag at all, including TY_13 (zero in 1,496 crops), so TY_13 being clean on that flag says little about partners. Toyama right-seat signers other than TY_13 have 0.166% any-flag (7 signers, 94,308 frames), and TY_13 has 0; so the baseline is also unusual among Toyama right-seat signers.

## 4. Left seat versus right seat

Mann-Whitney U on per-crop flag rates and on per-signer mean rates. Effect size is the rank-biserial r for left against right (negative: left lower; 0 is no difference).

| Level | Flag | n left / right | U test p | r |
|---|---|---|---|---|
| crop | wrist | 5994 / 6094 | 7e-08 | -0.016 |
| crop | jump | 5994 / 6094 | 0.99 | 0.000 |
| crop | inner edge | 5994 / 6094 | 0.007 | -0.003 |
| crop | any | 5994 / 6094 | 3e-09 | -0.018 |
| signer | wrist | 60 / 61 | 0.040 | -0.21 |
| signer | jump | 60 / 61 | 1.00 | 0.00 |
| signer | inner edge | 60 / 61 | 0.29 | -0.07 |
| signer | any | 60 / 61 | 0.012 | -0.26 |

Crop-level p-values are tiny only because there are 12,000 crops, and crops of one signer are not independent; the effect sizes are near 0. At signer level the effect is small to medium (r = -0.26 for any flag, p = 0.012, uncorrected): the typical right-seat signer has a higher rate (median per signer 0.041% right, 0.008% left). The pooled left rate is pulled up by IS_12; without IS_12 it is 0.034% left against 0.110% right. So the direction is the one the bias worry predicted (right seat more flags), but the size is about 0.08 percentage points of frames. At 2x the inner-edge threshold (10% of width) right is 0.090% against 0.040% left, still tiny.

Right seat with partner versus the TY_13 baseline (crop level): any p = 0.045, r = 0.04. One signer, unadjusted, so not evidence.

## 5. Sensitivity (each threshold at 0.5x and 2x, others unchanged)

Any-flag rate, % of frames (share of crops with a flag in brackets).

| Flag changed | 0.5x | 1x | 2x |
|---|---|---|---|
| wrist_mismatch (0.25 / 0.5 / 1.0 widths) | 1.41 (22.5%) | 0.106 (2.9%) | 0.021 (0.3%) |
| body_jump (0.25 and 15% / 0.5 and 30% / 1.0 and 60%) | 0.107 (2.9%) | 0.106 (2.9%) | 0.106 (2.9%) |
| inner_edge (2.5% / 5% / 10%) | 0.097 (2.8%) | 0.106 (2.9%) | 0.151 (3.4%) |

By seat at 0.5x wrist: left 1.34%, right 1.49%, TY_13 0.044%. At 2x inner edge: left 0.131%, right 0.170%, TY_13 0. Even at the loosest setting, no flag exceeds 1.5% of frames, and the left/right gap stays under 0.2 percentage points. The 0.5x wrist result reflects the continuous tail (hands crossing the body), not a separate population.

## 6. Who is flagged

2,089 flagged frames in 350 crops; 43 of 121 signers have none. The top 20 crops hold 37% of flagged frames, the top 50 crops 64%.

| Group | Any-flag rate | Note |
|---|---|---|
| IS_12 (left seat) | 4.45% (679 frames, 29 crops) | next signer: TY_09 0.55%, FO_05 0.50%, GM_13 0.48%, NR_05 0.44% |
| Pair IS_11-12 | 2.22% | only pair above 1% (of 61); next GM_13-14 0.33%, TY_09-10 0.29% |
| Signers above 1% | 1 of 121 | |

Top 20 crops by any-flag rate (all but the last are wrist mismatches; the last is inner edge):

| Clip | Frames | Flagged | Rate |
|---|---|---|---|
| IS_11-12_Lex_099_left | 129 | 70 | 54.3% |
| IS_11-12_Lex_088_left | 150 | 64 | 42.7% |
| IS_11-12_Lex_089_left | 164 | 69 | 42.1% |
| IS_11-12_Lex_056_left | 147 | 61 | 41.5% |
| IS_11-12_Lex_100_left | 157 | 53 | 33.8% |
| GM_13-14_Lex_032_right | 267 | 72 | 27.0% |
| IS_11-12_Lex_059_left | 127 | 34 | 26.8% |
| TY_03-04_Lex_070_left | 209 | 46 | 22.0% |
| IS_11-12_Lex_096_left | 149 | 32 | 21.5% |
| IS_11-12_Lex_055_left | 138 | 28 | 20.3% |
| FO_05-06_Lex_051_right | 116 | 23 | 19.8% |
| IS_11-12_Lex_057_left | 130 | 24 | 18.5% |
| IS_07-08_Lex_074_right | 245 | 45 | 18.4% |
| IS_11-12_Lex_047_left | 128 | 22 | 17.2% |
| IK_13-14_Lex_086_right | 198 | 33 | 16.7% |
| IS_11-12_Lex_098_left | 168 | 24 | 14.3% |
| IS_11-12_Lex_060_left | 133 | 17 | 12.8% |
| IS_11-12_Lex_068_left | 131 | 16 | 12.2% |
| IS_11-12_Lex_093_left | 142 | 17 | 12.0% |
| IK_11-12_Lex_090_right | 118 | 14 | 11.9% (inner edge) |

Per-signer and per-pair rates for everyone are in `outputs/qc/intrusion_summary.csv` (`table = per_signer`, `per_pair`); per-crop rates in `intrusion_per_crop.csv`.

## 7. Contact sheets (local only)

Corpus video frames; never put them in a bundle. Landmarks drawn on the full frame: green box is the crop, orange strip the 5% inner-edge zone, cyan pose, red and magenta the left and right hand.

- `E:\JSL\jsl-regional\outputs\debug\intrusion\contact_flagged_12.jpg`: the 4 most severe frames for each flag (distinct crops), 12 frames. Two of the four body-jump frames are below the threshold (nearest misses, labelled).
- `E:\JSL\jsl-regional\outputs\debug\intrusion\contact_unflagged_4.jpg`: 4 random unflagged frames, 2 per seat.
- `E:\JSL\jsl-regional\outputs\debug\intrusion\contact_IS_11-12_left.jpg`: extra, 4 flagged frames of IS_12.

What they show:

| Flag | Frames seen | Cause |
|---|---|---|
| wrist_mismatch | 4 (IK x3, IS) | The signer's own hand overlapping the body or forearm; the hand model and pose wrist disagree. The partner is not in the crop |
| wrist_mismatch, IS_12 | 4 of the top crops | IS_12 sits with hands folded in the lap and is not signing in these frames; the hand model and pose wrist disagree on overlapping hands. Not the partner. IS_12 may be a listening signer in these clips; I only saw 4 frames, so this is a hint, not a finding |
| body_jump | 4 | NR_01-02 item 17 right (x5.81): a large dark object enters the crop and the pose model locks onto a small false body. This is a video artefact, not the partner. The other is a second flagged jump (x1.87) and two are nearest misses |
| inner_edge | 4 (GM, NS, NR, NR) | The signer's own arm extends toward the centre (direction signs and similar); hand correctly tracked, in the padding outside the crop. Real signing, not leakage |
| unflagged | 4 | One person in the crop, landmarks on that person |

Numbers and sheets agree, with one adjustment: the inner-edge and wrist flags measure the signer's own movement and body overlap, so a higher right-seat rate is signing space (arm reach toward the centre), not leakage. Flagged wrist frames are not faster signing either: median wrist speed 0.016 widths per frame at flagged frames against 0.023 overall; 14% are above the overall 90th percentile (10% expected). 68% of the 628 mismatch runs last one frame (median 1, max 71 frames).

## 8. Effect on the 70% QC rule

If flagged frames are treated as missing, crops that pass now but would fail:

| Rule | Passing now | Passing after | Crops that change |
|---|---|---|---|
| any_hand (current default) | 12,016 | 12,010 | 6 (0.05%) |
| data_dominant | 11,863 | 11,856 | 7 |
| sheet_dominant | 11,793 | 11,786 | 7 |

All 6 to 7 are IS_11-12 left crops (items 56, 88, 89, 99, 100) plus IS_07-08 item 74 right (and item 75 right for the dominant rules). The IS_11-12 ones are the hands-in-lap frames above, so treating them as missing would be wrong anyway. Clip ids: `outputs/qc/intrusion_summary.csv`, `table = qc_status`.

## 9. Caveats

- The flags test whether MediaPipe's pose and hand outputs agree and stay steady. A clip-long lock onto the partner without a jump would not trigger the body or wrist flags. It would however trigger the inner-edge flag or be obvious in the sheets, and the sheets show one person per crop. I did not measure partner pixels inside the crop directly.
- The no-partner baseline is one signer (TY_13, 100 crops, 6,901 frames). Expected flagged frames at the right-seat rate are about 6, and flags cluster, so zero is weak evidence either way. Toyama behaves differently on inner edge in general (no flags in any TY crop).
- Sixteen sheet frames plus four for IS_12 is a spot check, selected as the most extreme frames, not a random sample of all flags.
- Hand flags use observed frames only; interpolated hand frames and the stride of 2 (about 30 fps) are inherited from extraction. Thresholds are mine, set from the task, not tuned.
- Seat x handedness for left-handers is 3 signers per seat.
- Estimated effect on RQ3: the seat difference (right 0.11% against left 0.03% without IS_12) is small, but seat and signing space are linked, so a seat term can be kept in the variation analysis as a control.

## 10. Files

Added: `src/jslr/data/qc_intrusion.py`, `tests/test_qc_intrusion.py`, `outputs/qc/intrusion_per_crop.csv`, `outputs/qc/intrusion_summary.csv`, `outputs/figures/08_intrusion_by_seat.png` and `.csv`, `outputs/figures/08_intrusion_metric_distributions.png` and `.csv` (extra), `outputs/logs/intrusion_console.txt` (run log), and the three local-only sheets above. Reproduce: `uv run python -m jslr.data.qc_intrusion` (about 4 minutes). The per-crop and per-signer CSVs are keyed by signer id; the figures are aggregated.
