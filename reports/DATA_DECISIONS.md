# Data decisions (final, 2026-11-06)

Written for: the project team and Prof. Bono. Every number comes from `outputs/index/clip_index.csv`, `outputs/cache/crop_stats.csv` and the lists under `outputs/qc/`, counted with `jslr.data.dataset.clean_rows` and `jslr.data.qc_activity`.

## 1. Final rules

| Rule | Value |
|---|---|
| Absent signer | TY_14 (100 crops) is never in the data: no signer in the video |
| Main exclusion rule | `data_dominant`: keep a crop when the dominant hand is seen in at least 70% of frames |
| Dominant hand | Data-driven (median over a signer's crops of log2 of right over left wrist speed) where the score magnitude is at least 0.3, the annotation sheet's value otherwise. Differs from the sheet for IS_14, IS_08, IK_10, GM_14 |
| Sensitivity variant | `any_hand` (at least one hand seen in 70% of frames). The sheet-based dominant rule is kept for reference |
| Recording artifact | `NR_01-02_Lex_017_right`, dropped under every rule (`outputs/qc/excluded_artifacts.txt`) |
| Idle signer | 6 crops, dropped under every rule (`outputs/qc/excluded_inactive.txt`, section 2) |

`DEFAULT_RULE` in `src/jslr/data/dataset.py` is now `data_dominant`, and the three configs use it. The earlier results (any_hand, 12,016 crops) are kept as v1 for comparison.

## 2. Signing-activity check (`jslr.data.qc_activity`)

Per crop, in shoulder widths: path length and speed (motion energy) of the wrist, and the highest point of the hand relative to the shoulder line (negative is above the shoulders).

- **Hip line.** The stored pose stops at the wrists, so the hip line is an assumption: 1.0 shoulder widths below the shoulder line. Resting wrists in these recordings sit at 1.1 to 1.3, so a line at 1.2 or more cuts through hands that are resting in the lap. I chose 1.0 after looking at the contact sheets; the result at 1.2 and 1.4 is in the sensitivity table.
- **Flag.** Motion energy below 25% of the signer's median and the hand never rises above the hip line.
- **Deviation from the specified rule.** With the dominant hand only (as specified) 51 crops are flagged, but the contact sheets (`outputs/debug/activity/contact_dominant_rule_flagged_16.jpg`, local only) show that most of them are signers using the other hand, for example a hand at the face, while the dominant hand rests in the lap. That is signing. The final check uses the more active hand of the two, which flags 6 crops.

| Hip line (shoulder widths) | Flagged, dominant hand only | Flagged, more active hand (final) |
|---|---|---|
| 1.0 (used) | 51 | 6 |
| 1.2 | 35 | 1 |
| 1.4 | 2 | 0 |

(energy fraction 25%; other fractions in `outputs/qc/activity_sensitivity.csv`.)

**Result: 6 of 11,862 crops (0.05%), far under the 3% stop limit.** The contact sheet of the 6 shows each signer sitting still with the hands in the lap while the partner signs, so they are excluded.

| Where | Flagged crops |
|---|---|
| By prefecture | GM 2, NS 1, TY 3, all others 0 |
| By item | 7, 19, 35, 50, 50, 64 (spread over the session, no late-item cluster) |
| By signer | 5 signers (GM_05, GM_19, NS_01, TY_03 twice, TY_09); no signer has more than 2 |
| By seat | all 6 are left-seat crops (too few to say anything about seats) |

The two Gunma crops are both item 50. I did not look into why. Per-crop tables with signer ids (`activity_per_crop.csv`, `activity_by_signer.csv`) stay local and are not bundled.

## 3. Crop counts per prefecture

Crops that remain after each rule. The artifact crop is applied in every column after the index.

| Prefecture | In index | Signer present | Sheet dominant | any_hand | data_dominant | Final (data_dominant + idle list) |
|---|---|---|---|---|---|---|
| Gunma | 2000 | 2000 | 1906 | 1984 | 1976 | 1974 |
| Nara | 1992 | 1992 | 1976 | 1990 | 1976 | 1976 |
| Nagasaki | 1600 | 1600 | 1557 | 1573 | 1557 | 1556 |
| Fukuoka | 1600 | 1600 | 1556 | 1591 | 1556 | 1556 |
| Ishikawa | 1400 | 1400 | 1375 | 1387 | 1378 | 1378 |
| Toyama | 1600 | 1500 | 1459 | 1494 | 1459 | 1456 |
| Ibaraki | 2000 | 2000 | 1963 | 1996 | 1960 | 1960 |
| **All** | 12192 | 12092 | 11792 | 12015 | 11862 | **11856** |

Per-prefecture drop from the signer-present crops under the final rule: GM 1.3%, NR 0.8%, NS 2.8%, FO 2.8%, IS 1.6%, TY 2.9%, IK 2.0%; all 1.95%. (Toyama's 1500 present-signer crops exclude TY_14; its drops include the two black clips.)

## 4. Final usable data

| Item | Value |
|---|---|
| Usable crops | 11,856 (v1: 12,016 under any_hand) |
| Signers | 121 (GM 20, NR 20, NS 16, FO 16, IS 14, TY 15, IK 20) |
| Fewest crops for one signer | 64 |
| Words | 100, each with about 118 crops |

## 5. What is still provisional

- The 70% threshold and the 0.3 handedness cutoff are conventions, not tuned values.
- The hip line is an assumption (section 2).
- The contact sheets were checked by eye on 6 flagged and 4 unflagged crops, not on every crop.
