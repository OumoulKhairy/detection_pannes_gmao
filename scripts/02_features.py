"""Étape 2 : OT typés -> prétraitement -> variables v2 à chaque date de coupure -> data/processed/snapshots_v2.parquet.

    python scripts/02_features.py
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from settings.params import DATA_PROCESSED
from src.data.make_dataset import load_data
from src.data.preprocess import prepare
from src.features.variables import construire_snapshots
from src.utils.logger import logger

if __name__ == "__main__":
    t0 = time.time()
    ot = prepare(load_data())
    snap = construire_snapshots(ot)
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    snap.to_parquet(DATA_PROCESSED / "snapshots_v2.parquet")
    logger.info(f"snapshots_v2 : {snap.shape} en {(time.time() - t0) / 60:.1f} min")
