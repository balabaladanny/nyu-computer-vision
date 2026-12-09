"""Dataset paths and loaders."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import tifffile

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
TRAIN_DIR = DATA / "training"
TEST_DIR = DATA / "hidden_test"
TRAIN_CSV = TRAIN_DIR / "train_ground_truth.csv"
SAMPLE_CSV = DATA / "sample_submission.csv"


def find_data_root():
    """Locate the extracted dataset (allows data/ or data/<zipname>/ layouts)."""
    global DATA, TRAIN_DIR, TEST_DIR, TRAIN_CSV, SAMPLE_CSV
    candidates = [DATA] + [p for p in DATA.glob("*") if p.is_dir()]
    for c in candidates:
        if (c / "sample_submission.csv").exists():
            DATA = c
            TRAIN_DIR = c / "training"
            TEST_DIR = c / "hidden_test"
            TRAIN_CSV = TRAIN_DIR / "train_ground_truth.csv"
            SAMPLE_CSV = c / "sample_submission.csv"
            return c
    raise FileNotFoundError(f"dataset not found under {DATA}")


def region_dir(split_dir: Path, sample_id: str) -> Path:
    subject, _, region = sample_id.partition("__")
    return split_dir / subject / region


def load_pair(rdir: Path):
    iv = tifffile.imread(rdir / "invivo.tif")
    ex = tifffile.imread(rdir / "exvivo.tif")
    return iv, ex


def load_train_gt() -> pd.DataFrame:
    df = pd.read_csv(TRAIN_CSV)
    df["invivo_instances"] = df["invivo_instances"].apply(json.loads)
    df["exvivo_instances"] = df["exvivo_instances"].apply(json.loads)
    df["match_pairs"] = df["match_pairs"].apply(json.loads)
    return df


def train_ids():
    return list(pd.read_csv(TRAIN_CSV, usecols=["sample_id"])["sample_id"])


def test_ids():
    return list(pd.read_csv(SAMPLE_CSV, usecols=["sample_id"])["sample_id"])
