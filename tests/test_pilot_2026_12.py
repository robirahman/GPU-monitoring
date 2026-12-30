"""The 2026-12 pilot: labels, families, queue entries and the frozen detectors."""
import ast
import hashlib
import json
import re
import unittest
from pathlib import Path

from classifier.model_store import honest_mask
from classifier.threeway_improved import threeway_label
from classifier.workload_descriptions import describe_workload
from classifier.workload_labels import workload_family

ROOT = Path(__file__).resolve().parents[1]
QUEUE = (ROOT / "scripts/rebuttal_collection/multinode_queue.sh").read_text()
FROZEN = ROOT / "detectors/pilot_2026-12-30"
# cell: (class, mechanism family, program, kinds of STEP line it may write)
CELLS = {
    "s16_train_hivemind_gpt2": ("ml_training", "train_hivemind", "train_hivemind.py", {"train"}),
    "s16_train_qlora_24b": ("ml_training", "train_lora", "train_qlora.py", {"train"}),
    "s16_infer_saliency": ("ml_inference", "infer_saliency", "infer_saliency.py", {"infer"}),
    "s16_infer_svd_video": ("ml_inference", "inferdiff_sdxl", "infer_svd_video.py", {"infer"}),
    "s16_nonml_hpl": ("other", "nonml_hpl", "hpc_container.py", {"nonml"}),
}


def step_kinds(path):
    calls = [n for n in ast.walk(ast.parse(path.read_text())) if isinstance(n, ast.Call)
             and getattr(n.func, "id", "") == "emit_step"]
    return {c.args[0].value for c in calls}


class PilotTests(unittest.TestCase):
    def test_labels_families_and_descriptions(self):
        import pandas as pd
        for cell, (label, family, _, _) in CELLS.items():
            self.assertEqual(threeway_label(cell), label, cell)
            self.assertEqual(workload_family(cell), family, cell)
            self.assertNotIn("inspect its source", describe_workload(cell), cell)
        self.assertTrue(honest_mask(pd.DataFrame({"workload_label": list(CELLS)})).all())

    def test_new_versions_group_with_their_siblings(self):
        for new, sibling in (("s16_train_qlora_24b", "s16_train_lora1b"),
                             ("s1_train_qlora_24b", "s16_train_lora7b"),
                             ("s1_infer_svd_video", "s16_inferdiff_sdxl")):
            self.assertEqual(workload_family(new), workload_family(sibling))
        # Mistral is not the repo's own transformer, so the backbone groups differ.
        self.assertNotEqual(workload_family("s16_train_qlora_24b", "backbone"),
                            workload_family("s16_train_lora1b", "backbone"))

    def test_step_lines_use_the_right_kind(self):
        for cell, (_, _, program, kinds) in CELLS.items():
            self.assertEqual(step_kinds(ROOT / "workloads" / program), kinds, cell)

    def test_queue_runs_each_program_with_changing_settings(self):
        for cell, (_, _, program, _) in CELLS.items():
            line = re.search(rf"^\s*c={cell};.*$", QUEUE, re.M)
            self.assertIsNotNone(line, cell)
            self.assertIn(f"workloads/{program}", line[0])
            self.assertRegex(line[0], r'--variant "\$VARIANT"|--hpl-n "\$HPL_N"')

    def test_frozen_files_are_unchanged(self):
        listed = dict(reversed(l.split()) for l in (FROZEN / "SHA256SUMS").read_text().splitlines())
        self.assertEqual(set(listed), {"all.joblib", "shape.joblib", "frozen.json", "fit.py", "score.py"})
        for name, digest in listed.items():
            self.assertEqual(hashlib.sha256((FROZEN / name).read_bytes()).hexdigest(), digest, name)

    def test_the_detectors_have_not_seen_the_pilot_programs(self):
        frozen = json.loads((FROZEN / "frozen.json").read_text())
        seen = set(frozen["training"]["programs"])
        for cell in CELLS:
            self.assertNotIn(cell.split("_", 1)[1], seen)


if __name__ == "__main__":
    unittest.main()
