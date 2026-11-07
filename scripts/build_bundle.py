"""Build `reports/progress_bundle.zip`: aggregate files only.

    uv run python scripts/build_bundle.py

Included: reports, figures and their CSVs, per-run `metrics.json`, `config.yaml`, `per_word.csv`, the final-model
`info.json` and `labels.json` (no weights), aggregate QC tables, the activity sensitivity table.
Left out and listed in `reports/BUNDLE_EXCLUDED.txt` inside the zip: any CSV with a signer, clip or pair column,
the figure that goes with it, predictions, QC lists of crop ids, contact sheets, landmarks, video frames.
"""
from __future__ import annotations

import csv
import re
import zipfile
from pathlib import Path

from jslr.config import REPO_ROOT, load_paths

PERSON_COLUMNS = {"signer_id", "clip_id", "pair_id", "signer", "clip"}
AGGREGATE_QC = {"activity_by_item_band.csv", "activity_by_prefecture.csv", "activity_sensitivity.csv"}


def person_level(path: Path) -> bool:
    with path.open(encoding="utf-8-sig", newline="") as f:
        header = next(csv.reader(f), [])
    if PERSON_COLUMNS & {h.strip().lower() for h in header}:
        return True
    return bool(re.search(r"(GM|NR|NS|FO|IS|TY|IK)_\d{2}", path.read_text(encoding="utf-8-sig")))   # ids in cells


def collect(root: Path) -> tuple[list[tuple[Path, str]], list[str]]:
    keep: list[tuple[Path, str]] = []
    left_out: list[str] = []

    def add(p: Path, name: str) -> None:
        keep.append((p, name))

    for p in sorted((REPO_ROOT / "reports").glob("*.md")):
        add(p, f"reports/{p.name}")
    fig = root / "figures"
    for p in sorted(fig.glob("*")):
        if p.suffix == ".csv" and person_level(p):
            left_out.append(f"outputs/figures/{p.name}  (person-level rows)")
            continue
        if p.suffix == ".png" and (fig / f"{re.sub(r'_dark$', '', p.stem)}.csv").exists() and \
                person_level(fig / f"{re.sub(r'_dark$', '', p.stem)}.csv"):
            left_out.append(f"outputs/figures/{p.name}  (figure of person-level rows)")
            continue
        if p.suffix in (".csv", ".png"):
            add(p, f"outputs/figures/{p.name}")
    for d in sorted((root / "runs").glob("*")):
        for name in ("metrics.json", "config.yaml", "per_word.csv"):
            if (d / name).exists():
                add(d / name, f"outputs/runs/{d.name}/{name}")
        if (d / "predictions.csv").exists():
            left_out.append(f"outputs/runs/{d.name}/predictions.csv  (per signer and clip)")
    for name in ("info.json", "labels.json"):
        if (root / "final_model" / name).exists():
            add(root / "final_model" / name, f"outputs/final_model/{name}")
    for name in sorted(AGGREGATE_QC):
        if (root / "qc" / name).exists():
            add(root / "qc" / name, f"outputs/qc/{name}")
    for p in sorted((root / "qc").glob("*")):
        if p.name not in AGGREGATE_QC:
            left_out.append(f"outputs/qc/{p.name}  (crop or signer ids)")
    left_out += ["outputs/logs/extract_log.csv  (per clip)", "outputs/index/clip_index.csv  (per clip)",
                 "outputs/debug/  (video frames, contact sheets)", "outputs/landmarks/, outputs/cache/ (landmarks, features)",
                 "outputs/final_model/weights.pt, normalization.npz  (model files; not aggregates)"]
    return keep, left_out


def main() -> None:
    root = load_paths()["output_root"]
    keep, left_out = collect(root)
    out = REPO_ROOT / "reports" / "progress_bundle.zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for p, name in keep:
            z.write(p, name)
        z.writestr("reports/BUNDLE_EXCLUDED.txt", "Left out of the bundle (signer ids, per-signer or per-clip rows, frames):\n"
                   + "\n".join(left_out) + "\n")
    (REPO_ROOT / "reports" / "BUNDLE_EXCLUDED.txt").write_text("\n".join(left_out) + "\n", encoding="utf-8")
    print(f"{out}: {len(keep)} files + exclusion list ({len(left_out)} entries left out)")


if __name__ == "__main__":
    main()
