#!/usr/bin/env python3
"""Measure whether more kinds of programs help a detector recognise training it has never seen.

    python -m diverse_corpus.evaluate compare   # development programs only; run as often as you like
    python -m diverse_corpus.evaluate freeze    # fit the winner and fix its threshold; then commit it
    python -m diverse_corpus.evaluate test      # reserved programs, once

Rules, fixed on 2026-12-31 before anything was recorded:
  - A window is 30 s, every 15 s. It is training if weights were updated in it, according to the log.
  - Sibling programs are always held out together, so each window is scored by a detector that
    never saw its program or a close relative.
  - Score: share of training windows caught at the threshold where 1% of all other windows are
    flagged, averaged over training programs.
  - "compare" tries four recipes, and "freeze" takes the one with the highest score.
"""
import argparse
import hashlib
import json
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

from classifier.model_store import load
from classifier.threeway_improved import compute_sample_weights
from classifier.twostage import stage2_feature_mask
from classifier.window_labels import label_windows, parse_work_log, work_intervals
from diverse_corpus.programs import programs, split
from diverse_corpus.run import OUT, ROOT
from h200_campaign.score_nvml import frozen
from scripts.score_recording import features

RESULTS = OUT.parent / "results"
OLD = ROOT / "detectors" / "single_gpu_2026-12-31"
COLUMNS = joblib.load(OLD / "detector.joblib")["columns"]
SHAPE = [c for c, keep in zip(COLUMNS, stage2_feature_mask(COLUMNS)) if keep]
RECIPES = {"new": (False, COLUMNS), "new, shape only": (False, SHAPE),
           "new + H200 campaign": (True, COLUMNS), "new + H200 campaign, shape only": (True, SHAPE)}
FALSE_ALARMS, FOLDS, PER_RUN = 0.01, 10, 24


def read(log):
    """Windows of one recording, labelled by what its log says was running."""
    name, setting, run_id = log.name.removesuffix(".log.gz").split("_")[2:]
    recording, = log.parent.glob(f"*_{run_id[:8]}_*.parquet")
    w = features(recording, load()[1])
    truth = label_windows(w.window_start, w.window_end, work_intervals(parse_work_log(log)["events"]))["label"]
    order = np.arange(len(w))
    return w[COLUMNS].replace([np.inf, -np.inf], np.nan).fillna(0).astype("float32").assign(
        program=name, group=programs()[name]["group"], setting=setting, run_id=run_id, window_start=w.window_start, truth=truth,
        gpu_name=pd.read_parquet(recording, columns=["gpu_name"]).gpu_name.iloc[0],
        fit=(order * PER_RUN // len(w)) != ((order - 1) * PER_RUN // len(w)))


def windows(side):
    logs = sorted((OUT / side).glob("*.log.gz"))
    if not logs:
        raise SystemExit(f"no recordings in {OUT / side}")
    with ProcessPoolExecutor(4) as pool:
        table = pd.concat(pool.map(read, logs), ignore_index=True)
    if table.gpu_name.nunique() > 1:
        raise SystemExit(f"recordings from different GPUs can't be mixed: {sorted(table.gpu_name.unique())}")
    return table


def campaign(table):
    """Fitting windows of the earlier H200 campaign, or nothing on another GPU."""
    if "H200" not in table.gpu_name.iloc[0]:
        return None
    old = pd.read_parquet(OLD / "training_windows.parquet", filters=[("source", "==", "h200"), ("fit", "==", True)])
    return old[[*COLUMNS, "group", "truth"]]


def fit(rows, columns):
    y = rows.truth.eq("ml_training").to_numpy()
    weight = compute_sample_weights(y, groups=rows.group.to_numpy(), beta=.9999)
    forest = RandomForestClassifier(100, min_samples_leaf=2, max_features="sqrt", random_state=0, n_jobs=1)
    return forest.fit(rows[columns].fillna(0).to_numpy("float32"), y, sample_weight=weight)


def say(model, rows, columns):
    return model.predict_proba(rows[columns].to_numpy("float32"))[:, 1]


def held_out(job):
    """Score the held-out groups with a detector fitted on the rest, or on only some of the rest."""
    table, extra, columns, out, keep = job
    rows = table[table.fit & ~table.group.isin(out)]
    if keep is not None:
        rows = rows[rows.group.isin(keep)]
    if extra is not None:
        rows = pd.concat([rows, extra])
    target = table[table.group.isin(out)]
    return pd.Series(say(fit(rows, columns), target, columns), target.index)


def summary(table, p):
    """Average recall at 1% false alarms and AUC over training programs, and who causes the false alarms."""
    yes, no = table.truth.eq("ml_training"), table.truth.ne("ml_training")
    cut = float(np.quantile(p[no], 1 - FALSE_ALARMS))
    caught = (p[yes] > cut).groupby(table.program[yes]).mean()
    auc = [roc_auc_score(np.r_[np.ones(len(g)), np.zeros(no.sum())], np.r_[g, p[no]]) for _, g in p[yes].groupby(table.program[yes])]
    alarms = (p[no] > cut).groupby(table.program[no]).mean()
    return dict(recall=float(caught.mean()), auc=float(np.mean(auc)), threshold=cut, caught=caught.round(3).to_dict(),
                false_alarms=alarms[alarms > 0].sort_values(ascending=False).round(3).to_dict())


def compare(args):
    table = windows("dev")
    done, want = set(table.program), {n for n, side in split().items() if side == "dev"}
    if want - done and not args.partial:
        raise SystemExit(f"not recorded yet: {sorted(want - done)}. Use --partial for an early look")
    old = campaign(table)
    kinds = table.program.map(lambda n: programs()[n]["kind"]).groupby(table.group).agg(lambda k: "ml_training" in set(k))
    groups = pd.Series(kinds.sort_values().index).sample(frac=1, random_state=0)
    groups = sorted(groups, key=lambda g: kinds[g])                      # deal training and other groups out evenly
    folds = [groups[i::FOLDS] for i in range(FOLDS)]
    recipes = {n: r for n, r in RECIPES.items() if old is not None or not r[0]}
    jobs, where = [], []
    for name, (with_old, columns) in recipes.items():
        jobs += [(table, old if with_old else None, columns, f, None) for f in folds]
        where += [(name, "all", 0)] * len(folds)
    # Learning curve: how the score changes with the number of programs to learn from.
    rng = np.random.default_rng(0)
    trainers, others = [g for g in groups if kinds[g]], [g for g in groups if not kinds[g]]
    for varied, fixed in ((trainers, others), (others, trainers)):
        for n in (4, 8, 12):
            for repeat in range(5):
                for f in folds:
                    pool = [g for g in varied if g not in f]
                    if n < len(pool):
                        keep = [*rng.choice(pool, n, replace=False), *fixed]
                        jobs.append((table, None, COLUMNS, f, keep))
                        where.append((f"{n} {'training' if varied is trainers else 'other'}", "curve", repeat))
    with ProcessPoolExecutor(4) as pool:
        parts = list(pool.map(held_out, jobs))
    scores = {}
    for key, part in zip(where, parts):
        scores.setdefault(key, []).append(part)
    result = {k: summary(table, pd.concat(v).reindex(table.index)) for k, v in scores.items() if sum(map(len, v)) == len(table)}
    rows = {n: result[n, "all", 0] for n in recipes}
    best = max(rows, key=lambda n: rows[n]["recall"])
    curve = pd.DataFrame([dict(learned_from=n + " groups", recall=r["recall"], auc=r["auc"]) for (n, w, _), r in result.items() if w == "curve"])
    curve = curve.groupby("learned_from", sort=False).agg(recall=("recall", "mean"), spread=("recall", "std"), auc=("auc", "mean")) if len(curve) else curve
    RESULTS.mkdir(parents=True, exist_ok=True)
    pd.concat(scores[best, "all", 0]).reindex(table.index).to_frame("p").join(table[["program", "setting", "run_id", "window_start", "truth"]]).to_parquet(
        RESULTS / "heldout.parquet", index=False)
    (RESULTS / "compare.json").write_text(json.dumps(dict(
        best=best, complete=not want - done, gpu=table.gpu_name.iloc[0], windows=len(table), programs=len(done), recipes=rows,
        curve=curve.round(3).reset_index().to_dict("records")), indent=1) + "\n")
    print(pd.DataFrame({n: dict(recall=r["recall"], auc=r["auc"]) for n, r in rows.items()}).T.round(3).to_string())
    print(f"\nbest: {best}\ntraining caught: {rows[best]['caught']}\nfalse alarms from: {rows[best]['false_alarms']}")
    print("\nWith fewer groups of programs to learn from (recipe \"new\"):\n" + curve.round(3).to_string())


def freeze(args):
    found = json.loads((RESULTS / "compare.json").read_text())
    if not found["complete"]:
        raise SystemExit("compare was run on part of the programs; finish recording and run it again")
    if (RESULTS / "frozen.json").exists():
        raise SystemExit("already frozen")
    table = windows("dev")
    with_old, columns = RECIPES[found["best"]]
    rows = table[table.fit]
    model = fit(pd.concat([rows, campaign(table)]) if with_old else rows, columns)
    joblib.dump(dict(columns=columns, model=model), RESULTS / "detector.joblib", compress=3)
    digest = hashlib.sha256((RESULTS / "detector.joblib").read_bytes()).hexdigest()
    (RESULTS / "frozen.json").write_text(json.dumps(dict(
        recipe=found["best"], gpu=found["gpu"], threshold=found["recipes"][found["best"]]["threshold"],
        flag_rule="training probability > threshold", programs=sorted(set(table.program)), sha256={"detector.joblib": digest}), indent=1) + "\n")
    print(f"frozen in {RESULTS}. Commit and push it before running the test.")


def test(args):
    answer = RESULTS / "test.json"
    if answer.exists():
        raise SystemExit(f"{answer} exists: the test is run once")
    side = split()
    done = {log.name.split("_")[2] for log in (OUT / "test").glob("*.log.gz")}
    if {n for n in side if side[n] == "test"} - done:
        raise SystemExit("some reserved programs are not recorded yet")
    for name in ("frozen.json", "detector.joblib"):
        git = ["git", "-C", str(ROOT)]
        if subprocess.run([*git, "cat-file", "-e", f"@{{upstream}}:./{(RESULTS / name).relative_to(ROOT)}"], capture_output=True).returncode \
                or subprocess.run([*git, "diff", "--quiet", "@{upstream}", "--", str(RESULTS / name)]).returncode:
            raise SystemExit(f"commit and push {RESULTS / name} first, so the result can be trusted")
    table, out = windows("test"), {}
    for name, folder in (("this corpus", RESULTS), ("retrained 2026-12-31", OLD)):
        bundle, threshold = frozen(folder)
        p = pd.Series(say(bundle["model"], table, bundle["columns"]), table.index)
        table[f"p, {name}"] = p
        yes, no = table.truth.eq("ml_training"), table.truth.ne("ml_training")
        by_program = (p > threshold).groupby([yes, table.program]).mean()
        rng, r = np.random.default_rng(0), summary(table, p)
        ci = lambda x: np.quantile([rng.choice(x, len(x)).mean() for _ in range(5000)], [.025, .975]).round(3).tolist()
        out[name] = dict(caught=float(by_program[True].mean()), caught_95ci=ci(by_program[True].to_numpy()),
                         false_alarms=float((p[no] > threshold).mean()), false_alarms_by_program_95ci=ci(by_program[False].to_numpy()), auc=r["auc"],
                         caught_at_exactly_1pct=r["recall"], caught_by_program=by_program[True].round(3).to_dict(),
                         false_alarms_by_program=by_program[False].round(3).to_dict())
    table.drop(columns=COLUMNS).to_parquet(RESULTS / "test.parquet", index=False)
    answer.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("compare", "freeze", "test"))
    ap.add_argument("--partial", action="store_true", help="compare before all programs are recorded")
    args = ap.parse_args()
    {"compare": compare, "freeze": freeze, "test": test}[args.what](args)


if __name__ == "__main__":
    main()
