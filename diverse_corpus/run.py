#!/usr/bin/env python3
"""Record the diverse corpus on one GPU.

    python -m diverse_corpus.run smoke              # 40 s of each program at its largest; about an hour
    python -m diverse_corpus.run record             # every program at three settings, 8 minutes each
    python -m diverse_corpus.run status             # what is done, what failed, what is left

Stop and restart "record" whenever you like: finished recordings are skipped. With
several GPUs, start one copy per GPU: --gpu 0 --share 1/4, --gpu 1 --share 2/4, ...
Recordings go to diverse_corpus/recordings/dev or test, never to data/, because every
older training script reads all of data/. Failed runs are kept in recordings/failed/.
"""
import argparse
import gzip
import hashlib
import json
import os
import pathlib
import random
import re
import signal
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd

from diverse_corpus.programs import programs, split

HERE = ROOT / "diverse_corpus"
OUT = pathlib.Path(os.environ.get("DIVERSE_OUT", HERE / "recordings"))
JAX_PYTHON = pathlib.Path(os.environ.get("JAX_PYTHON", ROOT / "venv-diverse-jax/bin/python"))
SETUP = 900                     # seconds allowed for loading before a run counts as stuck
WORK = {"ml_training": "train", "ml_inference": "infer", "other": "nonml"}
EXTRA = {"unet": {"infer"}, "ppo": {"infer"}, "dqn": {"infer"}}


def schedule():
    """Three rounds in random order; each round has every program once, at a different setting."""
    names, rng, plan = sorted(programs()), random.Random(20261231), []
    turn = {n: rng.randrange(3) for n in names}
    for r in range(3):
        plan += [(n, "abc"[(turn[n] + r) % 3]) for n in rng.sample(names, len(names))]
    return plan


def finished(name, setting, side):
    return any((OUT / side).glob(f"{programs()[name]['label']}_{setting}_*.log.gz"))


def problem(log, table, name, seconds):
    """Why this recording can't be used, or None."""
    done = re.search(r"^DONE (.*)$", log, re.M)
    if not done:
        errors = [line for line in log.splitlines() if re.search(r"Error|error:|not usable|Killed", line)]
        return "did not finish: " + (errors[-1].strip()[:150] if errors else "no error message")
    kinds = {k.split("=")[0] for k in done[1].split()}
    main_kind = WORK[programs()[name]["kind"]]
    if main_kind not in kinds or kinds - {main_kind} - EXTRA.get(name, set()):
        return f"logged {sorted(kinds)}"
    span = table.timestamp_epoch.max() - table.timestamp_epoch.min()
    if span < 0.9 * seconds:
        return f"only {span:.0f} s recorded"
    if len(table) < 0.8 * span:
        return f"{len(table)} readings in {span:.0f} s"
    if (table.gpu_utilization_pct > 0).mean() < 0.05:
        return "the GPU was idle"
    return None


def one(name, setting, seconds, gpu, folder):
    info = programs()[name]
    cell = f"{info['label']}_{setting}"
    run_id = hashlib.sha256(f"{cell} {time.time()}".encode()).hexdigest()[:12]
    python = str(JAX_PYTHON) if info["file"] == "jaxed.py" else sys.executable
    seed = int(hashlib.sha256(cell.encode()).hexdigest()[:6], 16)
    tiny = ["--tiny"] if os.environ.get("DIVERSE_TINY") else []          # tests only
    folder.mkdir(parents=True, exist_ok=True)
    log = folder / f"{cell}_{run_id}.log"
    command = [sys.executable, str(ROOT / "scripts/run_workload.py"), "--workload", cell, "--run-id", run_id, "--gpu-index", str(gpu),
               "--no-dcgm", "--output-dir", str(folder.resolve()), "--", python, str(HERE / info["file"]), name,
               "--setting", setting, "--duration", str(seconds), "--seed", str(seed), *tiny]
    with open(log, "w") as f:
        child = subprocess.Popen(command, stdout=f, stderr=subprocess.STDOUT, cwd=ROOT, start_new_session=True,
                                 env={**os.environ, "PYTHONUNBUFFERED": "1", "CUDA_DEVICE_ORDER": "PCI_BUS_ID"})
        try:
            child.wait(seconds + SETUP)
        except BaseException:
            os.killpg(child.pid, signal.SIGKILL)                          # the launcher and the program it started
            child.wait()
            if sys.exc_info()[0] is not subprocess.TimeoutExpired:
                raise
    files = list(folder.glob(f"{cell}_*_{run_id[:8]}_*.parquet"))
    table = pd.read_parquet(files[0]) if files else pd.DataFrame()
    why = problem(log.read_text(errors="replace"), table, name, seconds)
    return log, files, table, why


def pack(log, files, folder):
    """Move a run to its final folder, the log last: a run counts as finished once its log is there."""
    folder.mkdir(parents=True, exist_ok=True)
    for f in files:
        f.rename(folder / f.name)
    with gzip.open(folder / (log.name + ".gz.part"), "wt") as f:
        f.write(log.read_text(errors="replace"))
    (folder / (log.name + ".gz.part")).rename(folder / (log.name + ".gz"))
    log.unlink()


def smoke(args):
    folder, rows = OUT / "smoke", []
    names = [n for n in sorted(programs()) if re.fullmatch(args.only, n)]
    for name in names:
        log, files, t, why = one(name, args.setting, args.seconds or 40, args.gpu, folder)
        busy = t.iloc[len(t) // 3:] if len(t) else t
        rows.append(dict(program=name, problem=why or "", **({} if t.empty else dict(
            util=round(busy.gpu_utilization_pct.mean()), watts=round(busy.power_draw_w.mean()),
            peak_gb=round(t.mem_used_mb.max() / 1024, 1), clock=round(busy.sm_clock_mhz.mean())))))
        print(rows[-1], flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(folder / f"summary_{args.setting}_gpu{args.gpu}.csv", index=False)
    print("\n" + table.to_string(index=False))


def record(args):
    side, seconds = split(), args.seconds or 480
    part, of = map(int, args.share.split("/"))
    plan = [x for i, x in enumerate(schedule()) if i % of == part - 1 and re.fullmatch(args.only, x[0])]
    left = [x for x in plan if not finished(*x, side[x[0]])]
    print(f"{len(plan) - len(left)} of {len(plan)} done; about {len(left) * (seconds + 45) / 3600:.1f} hours left", flush=True)
    bad = 0
    for i, (name, setting) in enumerate(left):
        log, files, _, why = one(name, setting, seconds, args.gpu, OUT / f"running_gpu{args.gpu}")
        pack(log, files, OUT / ("failed" if why else side[name]))
        bad = bad + 1 if why else 0
        print(f"[{time.strftime('%H:%M')}] {i + 1}/{len(left)} {name} {setting}: {why or 'ok'}", flush=True)
        if bad == 5:
            raise SystemExit("five failures in a row: stopping so the machine isn't paid for nothing")


def status(args):
    side, plan = split(), schedule()
    left = [x for x in plan if not finished(*x, side[x[0]])]
    print(f"{len(plan) - len(left)} of {len(plan)} recorded")
    print("left:", " ".join(f"{n}/{s}" for n, s in left) or "nothing")
    for f in sorted((OUT / "failed").glob("*.log.gz")):
        print("failed:", f.name)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("smoke", "record", "status"))
    ap.add_argument("--only", default=".*", help="regular expression for program names")
    ap.add_argument("--setting", choices="abc", default="c", help="smoke only")
    ap.add_argument("--seconds", type=int)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--share", default="1/1", help="which part of the list this copy runs")
    args = ap.parse_args()
    {"smoke": smoke, "record": record, "status": status}[args.what](args)


if __name__ == "__main__":
    main()
