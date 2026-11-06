"""Transcribe the participant and recording tables of the JSL Corpus manual (v2, 2026-09-11)
into CSVs under configs/. Run once; the CSVs are the source of truth afterwards.

Source: manual Table 1 (recording dates), Table 2 (dialogues per task), Appendix 2 (participants).
Each signer is written as (age decade, gender). Pairs are consecutive odd/even participant numbers.
"""
from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "configs"

# code: (name, folder, recording start, recording end, dialogues per task Lex/AniN/Cur/Pro)
PREFECTURES = {
    "GM": ("Gunma", "01_Gunma", "2012-05-19", "2012-05-20", (10, 10, 0, 0)),
    "NR": ("Nara", "02_Nara", "2012-06-28", "2012-06-29", (10, 10, 0, 0)),
    "NS": ("Nagasaki", "03_Nagasaki", "2014-11-29", "2014-11-30", (8, 8, 8, 8)),
    "FO": ("Fukuoka", "04_Fukuoka", "2015-01-17", "2015-01-18", (8, 8, 8, 8)),
    "IS": ("Ishikawa", "05_Ishikawa", "2015-07-10", "2015-07-12", (7, 7, 7, 7)),
    "TY": ("Toyama", "06_Toyama", "2015-10-30", "2015-10-31", (8, 8, 8, 8)),
    "IK": ("Ibaraki", "07_Ibaraki", "2016-11-11", "2016-11-12", (10, 10, 10, 10)),
}

# Appendix 2, one tuple per signer in participant order (01, 02, ...): (decade, gender)
SIGNERS = {
    "GM": [(50, "F"), (50, "F"), (70, "M"), (70, "M"), (30, "M"), (30, "M"), (30, "F"), (30, "F"),
           (60, "F"), (60, "F"), (70, "F"), (70, "F"), (40, "F"), (40, "F"), (40, "M"), (40, "M"),
           (50, "M"), (50, "M"), (60, "M"), (60, "M")],
    "NR": [(70, "M"), (70, "M"), (50, "F"), (50, "F"), (60, "M"), (60, "M"), (70, "F"), (70, "F"),
           (60, "F"), (60, "F"), (40, "M"), (40, "M"), (30, "F"), (30, "F"), (30, "M"), (30, "M"),
           (50, "M"), (50, "M"), (40, "F"), (40, "F")],
    "NS": [(70, "F"), (70, "F"), (30, "F"), (50, "F"), (70, "F"), (70, "F"), (50, "M"), (30, "M"),
           (60, "M"), (70, "M"), (40, "F"), (40, "F"), (70, "M"), (70, "M"), (40, "M"), (40, "M")],
    "FO": [(70, "F"), (60, "F"), (40, "F"), (40, "F"), (80, "F"), (70, "F"), (40, "F"), (50, "F"),
           (40, "M"), (50, "M"), (40, "M"), (40, "M"), (70, "M"), (70, "M"), (70, "M"), (70, "M")],
    "IS": [(70, "M"), (70, "M"), (20, "M"), (20, "M"), (50, "M"), (50, "M"), (80, "M"), (80, "M"),
           (60, "M"), (60, "M"), (30, "M"), (30, "M"), (40, "M"), (40, "M")],
    "TY": [(60, "M"), (60, "M"), (50, "F"), (50, "F"), (60, "F"), (70, "F"), (60, "M"), (60, "M"),
           (60, "F"), (60, "F"), (40, "F"), (40, "F"), (40, "M"), (30, "M"), (40, "M"), (40, "M")],
    "IK": [(70, "F"), (70, "F"), (80, "M"), (80, "M"), (60, "F"), (60, "F"), (30, "M"), (30, "M"),
           (30, "F"), (30, "F"), (40, "M"), (40, "M"), (60, "M"), (60, "M"), (50, "F"), (50, "F"),
           (50, "M"), (50, "M"), (40, "F"), (40, "F")],
}


SHEET = (OUT.parent / "third_party" / "nii-jsl-corpus-pipelines" / "signing-space-analysis-pipeline"
         / "input_lists" / "signers.csv")


def add_sheet_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Add handedness (only the pinned repo's annotation sheet has it) and an age cross-check.

    Ages stay as in the manual. `age_sheet_differs` marks signers where the sheet disagrees; the
    Lex caption banners (left-right ages per pair) side with the manual for FO_01-02, FO_05-06,
    NS_05-06 and NS_07-08. TY_13-14 disagrees with both, so it is unresolved.
    """
    sheet = pd.read_csv(SHEET).set_index("signer_id")
    assert set(sheet.index) == set(df.signer_id), "sheet and manual list different signers"
    df = df.copy()
    df["handedness"] = df.signer_id.map(sheet.handedness)
    df["handedness_note"] = df.signer_id.map(sheet.note).fillna("")
    df["age_sheet"] = df.signer_id.map(sheet.age).astype(int)
    df["age_sheet_differs"] = df.age_sheet != df.age_decade
    assert (df.signer_id.map(sheet.gender) == df.gender).all(), "gender disagrees with the sheet"
    return df


def main() -> None:
    pref_rows = [
        {"code": c, "prefecture": n, "video_folder": f, "rec_start": s, "rec_end": e,
             "lex_dialogues": d[0], "anin_dialogues": d[1], "cur_dialogues": d[2], "pro_dialogues": d[3]}
        for c, (n, f, s, e, d) in PREFECTURES.items()
    ]
    pd.DataFrame(pref_rows).to_csv(OUT / "prefectures.csv", index=False)

    rows = []
    for code, signers in SIGNERS.items():
        for i, (decade, gender) in enumerate(signers, start=1):
            pair_start = i if i % 2 == 1 else i - 1
            rows.append({
                "signer_id": f"{code}_{i:02d}", "prefecture": code, "participant_no": i,
                "pair_id": f"{code}_{pair_start:02d}-{pair_start + 1:02d}",
                "seat": "right" if i % 2 == 1 else "left",  # manual 3.4: odd = right of frame
                "age_decade": decade, "age_band": f"{decade}s", "gender": gender,
            })
    df = pd.DataFrame(rows)
    df = add_sheet_columns(df)
    df.to_csv(OUT / "signers.csv", index=False)

    # Sanity checks against the manual: 122 signers, 61 pairs, pair counts per prefecture.
    assert len(df) == 122 and df.pair_id.nunique() == 61
    expected = {c: d[0] for c, (*_, d) in PREFECTURES.items()}
    assert df.groupby("prefecture").pair_id.nunique().to_dict() == expected
    # Pairs share gender (manual 2.2).
    assert (df.groupby("pair_id").gender.nunique() == 1).all()
    print(f"wrote {len(df)} signers, {df.pair_id.nunique()} pairs")


if __name__ == "__main__":
    main()
