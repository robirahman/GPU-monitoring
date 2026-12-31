"""The H200 campaign's NVML recordings: complete, labelled by real updates, and out of reach of training code."""
import gzip
import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from classifier.data_sources import accelerator_files, pointer, sha256
from h200_campaign.score_nvml import NVML, ROOT, RUNS, frozen, truth


class H200RecordingTests(unittest.TestCase):
    def test_server_warmup_is_not_training(self):
        base = dict(pid=1, wall_ns=10_000_000_000, mono_ns=5_000_000_000)
        events = [dict(base, stream="serve", event="warmup_end"),
                  dict(base, stream="workload_gpu", event="optimizer_update", gpu_ref=0),
                  dict(base, stream="workload_gpu", event="gpu_time", gpu_ref=0, gpu_mono_ns=6_000_000_000),
                  dict(base, stream="marker_start", event="marker_sequence_start"),
                  dict(base, stream="marker_start", event="marker_sequence_end")]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "events.jsonl.gz"
            with gzip.open(path, "wt") as f:
                f.writelines(json.dumps(e) + "\n" for e in events)
            updates, markers = truth(path)
        self.assertEqual(updates.tolist(), [11.0])      # one update, at its GPU time
        self.assertEqual(markers.shape, (1, 2))

    def test_recordings_never_enter_the_training_corpus(self):
        self.assertNotIn(ROOT / "data", NVML.parents)
        self.assertFalse([p for p in accelerator_files() if "h200_followup" in p.parts or NVML in p.parents])

    def test_retrained_detector_is_frozen_and_never_saw_the_test_programs(self):
        folder = ROOT / "detectors" / "single_gpu_2026-12-31"
        bundle, threshold = frozen(folder)
        record = json.loads((folder / "frozen.json").read_text())
        self.assertEqual(threshold, record["threshold"])
        self.assertEqual(bundle["model"].n_features_in_, len(bundle["columns"]))
        reserved = json.loads((ROOT / "h200_campaign/partition/draw_result.json").read_text())["test"]
        reserved = {name for names in reserved.values() for name in names}
        self.assertFalse(reserved & set(record["programs"]))
        table = folder / "training_windows.parquet"
        if pointer(table) is None:
            self.assertEqual(sha256(table), record["sha256"][table.name])
            seen = pd.read_parquet(table, columns=["group", "programs", "kind"])
            for name in reserved - {"dit"}:             # "dit" is part of ordinary words
                self.assertFalse(seen.apply(lambda c: c.str.contains(name, case=False)).any().any(), name)

    def test_every_run_is_complete(self):
        for manifest in RUNS.rglob("manifest.json"):
            run = manifest.parent
            path = NVML / run.relative_to(RUNS).with_suffix(".parquet")
            if not json.loads(manifest.read_text())["sensors_on"]:
                self.assertFalse(path.exists())
                continue
            with self.subTest(run=run.name):
                self.assertTrue(path.is_file())
                if pointer(path) is None:               # skipped when LFS files are not downloaded
                    meta = json.loads((run / "c_nvml_meta.json").read_text())
                    self.assertEqual(len(pd.read_parquet(path, columns=["req_wall_ns"])), meta["rows"])


if __name__ == "__main__":
    unittest.main()
