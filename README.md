# jsl-regional

How Regional is JSL? Signer-independent sign recognition and regional variation across 7 prefectures.

**Live demo:** [https://jsl-app.ambitiousisland-1be3b1ed.southeastasia.azurecontainerapps.io/](https://jsl-app.ambitiousisland-1be3b1ed.southeastasia.azurecontainerapps.io/) (recognize a sign, explore regional variation per word, results)
See CLAUDE.md for the project brief and plan, `reports/` for progress and check reports.

## Setup
1. `uv sync --extra extract --extra model` (Python 3.11; mediapipe is pinned to 0.10.21, torch comes from the CUDA 12.8 index).
2. Edit `configs/paths.yaml` (video root, output root). Paths are never hard-coded elsewhere.
3. The JSL Colloquial Corpus videos are not in this repo and must not be redistributed.

## Reproduce
Run from the repo root. Each step is resumable and writes under `outputs/` (git-ignored).

| Step | Command | Output |
|---|---|---|
| Clip index (Lex, 2 rows per item file) | `uv run python -m jslr.data.lex_index` | `outputs/index/clip_index.csv` |
| Landmarks, 21 hand points (about 9 h on 8 workers) | `uv run python -m jslr.data.extract --workers 8` | `outputs/landmarks/`, `outputs/logs/` |
| QC statistics, exclusion lists | `uv run python -m jslr.data.qc`, notebook `06_extraction_qc` | `outputs/qc/` |
| Partner-intrusion check | `uv run python -m jslr.data.qc_intrusion` | `outputs/qc/intrusion_*`, `reports/INTRUSION_CHECK.md` |
| Train and evaluate | `uv run python -m jslr.train --config configs/gru.yaml --split signer` | `outputs/runs/<run_id>/` |
| Leave-one-prefecture-out (7 folds) | `... --split lopo_all` | per-fold and pooled `metrics.json`, `per_word.csv` |
| Signer-independent 5-fold CV (every clip tested once) | `... --split cv_all` | same |
| Variation, clustering, Mantel, age (RQ3) | `uv run python -m jslr.analysis.run` | `outputs/figures/09_*` |
| Variation vs accuracy drop (the link) | `uv run python -m jslr.analysis.report_link` | `outputs/figures/10_*` |
| Tests, lint | `uv run pytest`, `uv run ruff check src tests scripts` | |

Every run directory holds `config.yaml`, `metrics.json` (config, git commit, seed, versions, accuracies) and `per_word.csv`.
Models: `configs/dtw_knn.yaml`, `configs/gru.yaml`, `configs/transformer.yaml`; override values with `--set key=value`.
Splits are always by signer and keep both signers of a dialogue pair together (`src/jslr/data/splits.py`, tested).

## Demo
Web app in `demo/` (recognize a sign, regional explorer, results), hosted at [https://jsl-app.ambitiousisland-1be3b1ed.southeastasia.azurecontainerapps.io/](https://jsl-app.ambitiousisland-1be3b1ed.southeastasia.azurecontainerapps.io/). Run it with `uv run python demo/app.py`, or as a
container: `docker build -t jsl-demo .` then `docker run --rm -p 7860:7860 jsl-demo`. Cloud hosting steps are in
`demo/README.md`.

## Privacy
Do not publish per-signer landmark files, corpus frames or per-signer tables. Debug images under `outputs/debug/` are local only.
Check the corpus (IDR) terms before any public release.

## Credits
- Skobov and Bono (2023), "Making Body Movement in Sign Language Corpus Accessible for Linguists and Machines with
  Three-Dimensional Normalization of MediaPipe", Findings of EMNLP 2023: the direct predecessor.
- `third_party/nii-jsl-corpus-pipelines` (dgoptsii/nii-jsl-corpus-pipelines, MIT licence, pinned commit
  619e6798fbae414f9d699894ac31a0b8a2707ad2): preprocessing ideas, shoulder normalisation, gap filling, bootstrap statistics.
- The NII JSL Colloquial Corpus (Bono et al. 2014, 2020), supervised by Prof. Mayumi Bono.
