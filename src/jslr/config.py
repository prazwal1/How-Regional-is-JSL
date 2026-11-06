"""Project paths and the small reference tables transcribed from the corpus manual."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "configs"


def load_paths() -> dict[str, Path]:
    """Read configs/paths.yaml. Paths are never hard-coded elsewhere."""
    with open(CONFIG_DIR / "paths.yaml", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return {k: Path(v) for k, v in raw.items()}


def load_signers() -> pd.DataFrame:
    """122 signers from manual Appendix 2 (prefecture, pair, seat, age band, gender)."""
    return pd.read_csv(CONFIG_DIR / "signers.csv")


def load_prefectures() -> pd.DataFrame:
    """7 prefectures with recording dates and dialogues per task (manual Tables 1 and 2)."""
    return pd.read_csv(CONFIG_DIR / "prefectures.csv")


def load_items() -> pd.DataFrame:
    """The 100 Lex items (item_id = clip number in filenames), English word and our category."""
    return pd.read_csv(CONFIG_DIR / "items.csv")