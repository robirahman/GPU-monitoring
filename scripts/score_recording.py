#!/usr/bin/env python3
"""Ask the saved single-GPU detector what a recording looks like.

    python scripts/score_recording.py data/<recording>.parquet [more.parquet ...]

Prints the share of 30-second windows called training, inference or other. The
detector was fitted on most of the undisguised recordings in data/, so scores on
those files are flattering. Use your own recordings to test it.
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import pandas as pd

from classifier.model_store import load
from classifier.threeway_improved import _normalize_columns, sliding_windows


def score(path, detector, meta):
    frame = _normalize_columns(pd.read_parquet(path))
    # The windowing code carries these along; none of them is a feature.
    frame = frame.assign(run_id="recording", workload_label="recording", threeway_label="unknown")
    windows = sliding_windows(frame, meta["window_sec"], meta["stride_sec"],
                              run_level_mode=meta["run_level_mode"], work_events=None)
    if windows.empty:
        raise SystemExit(f"{path}: too short, a window needs {meta['window_sec']:.0f} seconds")
    X = windows.reindex(columns=meta["feature_cols"]).fillna(0).to_numpy("float32")
    return pd.Series(detector.predict(X))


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
    main(sys.argv[1:])
