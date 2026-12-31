#!/usr/bin/env python3
"""Ask the saved single-GPU detector what a recording looks like.

    python scripts/score_recording.py data/<recording>.parquet [more.parquet ...]
    python scripts/score_recording.py --h200 <recording>.parquet [more.parquet ...]

Prints the share of 30-second windows called training, inference or other. The
detector was fitted on most of the undisguised recordings in data/, so scores on
those files are flattering. Use your own recordings to test it.

--h200 uses the detector retrained on long H200 recordings instead, and prints the
share of windows above its threshold. It has only learned the H200.
"""
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd

from classifier.model_store import load
from classifier.threeway_improved import _normalize_columns, sliding_windows


def features(path, meta):
    frame = _normalize_columns(pd.read_parquet(path))
    # The windowing code carries these along; none of them is a feature.
    frame = frame.assign(run_id="recording", workload_label="recording", threeway_label="unknown")
    windows = sliding_windows(frame, meta["window_sec"], meta["stride_sec"],
                              run_level_mode=meta["run_level_mode"], work_events=None)
    if windows.empty:
        raise SystemExit(f"{path}: too short, a window needs {meta['window_sec']:.0f} seconds")
    return windows


def score(path, detector, meta):
    X = features(path, meta).reindex(columns=meta["feature_cols"]).fillna(0).to_numpy("float32")
    return pd.Series(detector.predict(X))


def main_h200(paths):
    from h200_campaign.score_nvml import frozen
    bundle, threshold = frozen(ROOT / "detectors" / "single_gpu_2026-12-31")
    _, meta = load()
    for path in paths:
        X = features(path, meta)[bundle["columns"]].fillna(0).to_numpy("float32")
        p = bundle["model"].predict_proba(X)[:, 1]
        print(f"{pathlib.Path(path).name}: {len(p)} windows, {(p > threshold).mean():.0%} flagged as training "
              f"(typical training score {pd.Series(p).median():.2f}, threshold {threshold:.2f})")


def main(paths):
    if not paths:
        raise SystemExit(__doc__)
    detector, meta = load()
    for path in paths:
        said = score(path, detector, meta)
        shares = said.value_counts(normalize=True)
        print(f"{pathlib.Path(path).name}: {len(said)} windows")
        for kind in ("ml_training", "ml_inference", "other"):
            print(f"  {kind:13s}{shares.get(kind, 0):6.0%}")


if __name__ == "__main__":
    main_h200(sys.argv[2:]) if sys.argv[1:2] == ["--h200"] else main(sys.argv[1:])
