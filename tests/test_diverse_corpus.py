"""The diverse corpus: the split, the labels, and every program at tiny size."""
import importlib
import json
import re
import time
import unittest

import pytest

from classifier.threeway_improved import threeway_label
from classifier.window_labels import label_windows, parse_work_log, work_intervals
from diverse_corpus.harness import Setting, run
from diverse_corpus.programs import HERE, SIBLINGS, SPLIT, draw, programs, split, tables

TABLE = programs()


class CorpusTests(unittest.TestCase):
    def test_the_split_is_the_one_that_was_drawn(self):
        self.assertEqual(json.loads(SPLIT.read_text())["test"], draw(TABLE)[1])

    def test_relatives_are_on_the_same_side(self):
        side = split()
        for group in SIBLINGS:
            self.assertEqual(len({side[n] for n in group}), 1, group)

    def test_labels_follow_the_kind_of_work(self):
        for name, p in TABLE.items():
            for setting in "abc":
                self.assertEqual(threeway_label(f"{p['label']}_{setting}"), p["kind"], name)
            self.assertTrue(p["what"], name)

    def test_nothing_is_based_on_the_h200_test_programs(self):
        text = "".join((HERE / f).read_text().lower() for f in ("train.py", "infer.py", "nonml.py", "jaxed.py"))
        self.assertIsNone(re.search(r"efficientnet|olmo|pythia|\bbark\b|\bdit\b|openmm|rapids|cudf", text))

    def test_the_readme_lists_the_programs(self):
        self.assertIn(tables(TABLE, split()), (HERE / "README.md").read_text())


def test_the_log_times_match_the_work(tmp_path):
    """Loading and pauses don't count as training, and the kinds don't blur together."""
    class Clock:
        gpu = False
        seed = wait = mark = pool = lambda *a: None

    truth = []

    def program(s):
        time.sleep(0.5)
        yield
        while True:
            for kind in ("train", "infer"):
                begin = time.time()
                time.sleep(0.3)
                truth.append((kind, begin, time.time()))
                yield kind
    log = tmp_path / "x.log"
    begin = time.time()
    with open(log, "w") as f:
        f.write("Run ID: 0123456789ab\n")
        run(program, Setting("a"), 2, Clock(), log=lambda kind, i, ts, start_ts, passes: f.write(
            f"STEP ts={ts:.6f} kind={kind} batch_idx={i} start_ts={start_ts}\n"))
    seen = work_intervals(parse_work_log(log)["events"])
    training = [(a, b) for k, a, b in truth if k == "train"]
    logged = seen[seen.work == "ml_training"]
    assert len(logged) == len(training)
    for (a, b), start, end in zip(training, logged.start, logged.end):
        assert abs(a - start) < 0.05 and abs(b - end) < 0.05
    assert label_windows([begin], [begin + 0.4], seen)["label"][0] == "other"


@pytest.mark.parametrize("name", TABLE)
def test_program_runs_and_only_training_changes_weights(name):
    file = TABLE[name]["file"].removesuffix(".py")
    needs = "jax" if file == "jaxed" else "torch"
    pytest.importorskip(needs)
    harness, module = importlib.import_module("diverse_corpus.harness"), importlib.import_module(f"diverse_corpus.{file}")
    backend = harness.Jax() if needs == "jax" else harness.Cupy() if name in getattr(module, "CUPY", ()) else harness.Torch()

    def weights(models):
        if needs == "jax":
            return [float(abs(x).sum()) for x in module.jax.tree.leaves(models)]
        return [float(t.double().abs().sum()) for m in models for t in (m.state_dict().values() if hasattr(m, "state_dict") else [m.detach()])]
    before = []

    def program(s):
        work = module.PROGRAMS[name](s)
        next(work)
        before.extend(weights(s.models))
        yield
        yield from work
    setting = Setting("b", tiny=True)
    counts = run(program, setting, 0.4, backend, log=lambda *a, **k: None)
    kind = {"ml_training": "train", "ml_inference": "infer", "other": "nonml"}[TABLE[name]["kind"]]
    assert counts[kind] > 0
    assert set(counts) - {kind} <= ({"infer"} if name in ("unet", "ppo", "dqn") else set())
    assert (weights(setting.models) != before) == (kind == "train")


if __name__ == "__main__":
    unittest.main()
