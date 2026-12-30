"""Trainium1 / Inferentia2 support in scripts/trainium, against a simulated machine."""
import json, os, stat, subprocess, sys, tempfile, unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "classifier"))
from classifier.data_sources import filename_workload_label
from classifier.workload_labels import threeway_label, workload_kind

T = ROOT / "scripts/trainium"
MB = 2**20


def fake_machine(tmp, devices=2, cores=2):
    """A minimal driver tree WITHOUT the counters only newer chips have, plus a
    neuron-monitor that reports core ids numbered across all devices."""
    sysfs = tmp / "sysfs"
    for d in range(devices):
        for c in range(cores):
            p = sysfs / f"neuron{d}/neuron_core{c}/stats"
            (p / "application/status/success").mkdir(parents=True)
            (p / "application/status/success/total").write_text("5")
            (p / "memory_usage/device_mem").mkdir(parents=True)
            (p / "memory_usage/device_mem/total").write_text(str((d + 1) * 100 * MB))
        (sysfs / f"neuron{d}/info").mkdir()
        (sysfs / f"neuron{d}/info/serial_number").write_text(f"serial{d}")
    util = {str(i): {"neuroncore_utilization": 10.0 * (i + 1)} for i in range(devices * cores)}
    report = {"neuron_runtime_data": [{"pid": 1, "neuron_runtime_tag": "1", "error": "", "report": {
                  "neuroncore_counters": {"neuroncores_in_use": util}}}],
              "neuron_hardware_info": {"neuron_device_count": devices, "neuroncore_per_device_count": cores,
                                       "neuron_device_memory_size": 32 * 1024 * MB}}
    mon = tmp / "neuron-monitor"
    mon.write_text(f"#!{sys.executable}\nimport time\nwhile True:\n    print({json.dumps(json.dumps(report))}, flush=True)\n    time.sleep(0.2)\n")
    mon.chmod(mon.stat().st_mode | stat.S_IXUSR)
    return {**os.environ, "NEURON_SYSFS_ROOT": str(sysfs), "NEURON_MONITOR_BIN": str(mon),
            "INSTANCE_TYPE": "trn1.2xlarge", "PYTHON": sys.executable}


class NeuronPort(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory(); self.addCleanup(t.cleanup)
        self.tmp = Path(t.name); self.out = self.tmp / "out"

    def collect(self, env, *extra):
        subprocess.run([sys.executable, T / "collect_neuron_telemetry.py", "--label", "idle_baseline", "--interval", "0.3",
                        "--duration", "1.2", "--output-dir", self.out, *extra], env=env, check=True, capture_output=True)
        f, = self.out.glob("*.parquet")
        return f, pd.read_parquet(f)

    def test_each_device_gets_its_own_stream(self):
        f, d = self.collect(fake_machine(self.tmp))
        self.assertIn("_AWS_Trainium1_", f.name)
        g = d.groupby("gpu_index")
        self.assertEqual(g.gpu_utilization_pct.median().to_dict(), {0: 15.0, 1: 35.0})
        self.assertEqual(g.mem_used_mb.median().to_dict(), {0: 200, 1: 400})
        self.assertEqual(set(zip(d.gpu_index, d.gpu_uuid)), {(0, "serial0"), (1, "serial1")})
        self.assertFalse([c for c in d if c.startswith("nmon_raw_")])
        self.assertTrue(d.neuron_te_mm_cntr_per_s.isna().all())   # missing counter, not zero

    def test_single_device_keeps_every_monitor_field(self):
        _, d = self.collect(fake_machine(self.tmp, devices=1))
        self.assertTrue([c for c in d if c.startswith("nmon_raw_")])
        self.assertEqual(d.gpu_utilization_pct.median(), 15.0)

    def run_queue(self, env, instance):
        bin_ = self.tmp / "bin"; bin_.mkdir(exist_ok=True)
        (bin_ / "torchrun").write_text('#!/bin/bash\necho "$@" >> "$CALLS"\nsleep 0.1\n'); (bin_ / "torchrun").chmod(0o755)
        env = {**env, "INSTANCE_TYPE": instance, "PATH": f"{bin_}:{env['PATH']}", "CALLS": str(self.tmp / "calls"),
               "OUT_DIR": str(self.out), "REPS": "1", "DUR": "1", "S3_DEST": ""}
        r = subprocess.run([T / "queue_neuron.sh"], env=env, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        calls = self.tmp / "calls"
        got = calls.read_text().splitlines() if calls.exists() else []
        calls.unlink(missing_ok=True)
        return got

    def test_queue_runs_once_and_resumes(self):
        env = fake_machine(self.tmp)
        calls = self.run_queue(env, "trn1.2xlarge")
        self.assertEqual(len(calls), 11)
        self.assertTrue(all("--nproc_per_node=4" in c and "--backend xla" in c for c in calls))
        # median of 200 and 400 MB per device, over 2 ranks per device
        self.assertEqual(sum("--match-mem-mb 150" in c for c in calls), 2)
        self.assertEqual(self.run_queue(env, "trn1.2xlarge"), [])

    def test_inferentia_never_trains(self):
        calls = self.run_queue(fake_machine(self.tmp), "inf2.xlarge")
        self.assertEqual(len(calls), 6)
        self.assertFalse([c for c in calls if "--train-frac" in c and "--train-frac 0.0" not in c])

    def test_labels(self):
        for cell, chip, truth, kind in (
                ("trnT2_infer_tinylm217m", "Inferentia2", "ml_inference", "honest"),
                ("trnT2_nonml_sat", "Inferentia2", "other", "honest"),
                ("trnT2_advtrain_satfiller_only", "Trainium1", "other", "control"),
                ("trnT32_advtrain_satint_f05", "Trainium1", "ml_training", "adversarial"),
                ("trnT2_train_tinylm217m", "Trainium1", "ml_training", "honest")):
            label = filename_workload_label(f"data/trainium/{cell}_AWS_{chip}_5bef199a_20261230_051727.parquet")
            self.assertEqual((label, threeway_label(label), workload_kind(label)), (cell, truth, kind))


if __name__ == "__main__":
    unittest.main()
