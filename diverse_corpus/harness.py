"""Runs one program for a fixed time and logs what kind of work it did, and when.

A program is a generator. It sets itself up and yields once. After that it does one
piece of work at a time and yields what that work was:
"train" (weights were updated), "infer" (a model ran, nothing was learned) or "nonml".

The three settings change more than size, and do so in the same way for every kind of
program, so that pauses or memory use alone don't give training away:
  a   small, runs steadily
  b   medium, copies its state to disk every minute or so
  c   large, takes a big memory pool at the start, and waits for the host now and then
"""
import argparse
import os
import random
import sys
import tempfile
import time
from collections import deque

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from workloads._step import emit_step


class Setting:
    """Call it with a value for a, b and c, plus a tiny one for tests on a CPU."""

    def __init__(self, name, tiny=False):
        self.name, self.tiny = name, tiny
        self.models = []            # what gets saved to disk; tests also check whether it changed
        self.loss = None            # the harness stops the run if this is no longer finite
        self._due = {}

    def __call__(self, a, b, c, tiny):
        return tiny if self.tiny else dict(a=a, b=b, c=c)[self.name]

    def due(self, what, seconds):
        """True once every so many seconds, starting one interval in."""
        now = time.time()
        if now - self._due.setdefault(what, now) < (0.2 if self.tiny else seconds):
            return False
        self._due[what] = now
        return True


class Torch:
    def __init__(self):
        import torch
        self.torch = torch
        self.gpu = torch.cuda.is_available()

    def seed(self, n):
        self.torch.manual_seed(n)

    def wait(self):
        if self.gpu:
            self.torch.cuda.synchronize()

    def mark(self):
        """A point in the GPU's queue that can be waited for."""
        event = self.torch.cuda.Event() if self.gpu else None
        if event:
            event.record()
        return event

    def pool(self, fraction):
        """Take a share of the memory up front. PyTorch keeps it and hands it out later."""
        if self.gpu:
            free, _ = self.torch.cuda.mem_get_info()
            block = self.torch.empty(int(free * fraction), dtype=self.torch.uint8, device="cuda")
            del block

    def save(self, models, path):
        state = [m.state_dict() if hasattr(m, "state_dict") else m for m in models]
        self.torch.save(state, path)


class Jax:
    def __init__(self):
        import jax
        self.jax = jax
        self.gpu = jax.default_backend() == "gpu"

    def seed(self, n):
        pass

    def wait(self):
        self.jax.effects_barrier()
        self.jax.block_until_ready(self.jax.live_arrays())

    def mark(self):
        self.wait()

    def pool(self, fraction):
        pass                        # JAX takes three quarters of the memory by itself

    def save(self, models, path):
        np.savez(path, *[np.asarray(x) for x in self.jax.tree.leaves(models)])


class Cupy:
    def __init__(self):
        try:
            import cupy
            self.cupy, self.gpu = cupy, cupy.cuda.runtime.getDeviceCount() > 0
        except ImportError:         # tests run these programs with NumPy
            self.cupy, self.gpu = None, False

    def seed(self, n):
        (self.cupy or np).random.seed(n)

    def wait(self):
        if self.gpu:
            self.cupy.cuda.Device().synchronize()

    def mark(self):
        return self.cupy.cuda.get_current_stream().record() if self.gpu else None

    def pool(self, fraction):
        if self.gpu:
            block = self.cupy.empty(int(self.cupy.cuda.Device().mem_info[0] * fraction), dtype="u1")
            del block

    def save(self, models, path):
        with open(path, "wb") as f:
            for x in models:
                np.save(f, self.cupy.asnumpy(x) if self.gpu else x)


def run(program, setting, seconds, backend, seed=0, log=emit_step):
    """Run until the time is up. Returns the number of pieces of work of each kind."""
    rng = random.Random(seed)
    backend.seed(seed)
    if setting.name == "c":
        backend.pool(rng.uniform(0.2, 0.6))
    work = program(setting)
    next(work)                      # set up; loading is not counted as work
    backend.wait()
    counts, index, kind, pieces, start, queue = {}, 0, None, 0, time.time(), deque()
    stop = start + seconds
    next_save, next_stall = start + rng.uniform(40, 80), start + rng.uniform(2, 10)

    def flush(end=None):
        """Log everything since start as one line, up to a second or so of work."""
        nonlocal index, pieces
        if not pieces:
            return
        if end is None:
            backend.wait()
            queue.clear()
            if setting.loss is not None and not np.isfinite(float(setting.loss)):
                raise SystemExit(f"loss is {float(setting.loss)}: this run is not usable")
            end = time.time()
        log(kind, index, passes=pieces, ts=end, start_ts=f"{start:.6f}")
        counts[kind] = counts.get(kind, 0) + pieces
        index, pieces = index + 1, 0

    def pause(seconds, before=lambda: None):
        nonlocal start
        flush()
        before()
        time.sleep(seconds)
        start = time.time()

    def save():
        with tempfile.TemporaryDirectory() as folder:
            backend.save(setting.models, os.path.join(folder, "state.npz"))

    while time.time() < stop:
        began = time.time()
        did = next(work)
        if did != kind:
            flush(began)
            kind, start = did, began
        pieces += 1
        # Programs queue work faster than the GPU does it. Let the queue get at most
        # about 0.1 s ahead, or the times in the log would be wrong.
        queue.append(backend.mark())
        while queue and len(queue) > min(8, 0.1 * pieces / max(time.time() - start, 1e-6)):
            event = queue.popleft()
            if event is not None:
                event.synchronize()
        now = time.time()
        if now - start > 1:
            pause(0)
        if setting.name == "b" and now > next_save:
            pause(rng.uniform(0.5, 4), save)
            next_save = time.time() + rng.uniform(40, 80)
        if setting.name == "c" and now > next_stall:
            pause(rng.uniform(0.2, 3))
            next_stall = time.time() + rng.uniform(2, 25)
    flush()
    return counts


def main(programs, backend):
    ap = argparse.ArgumentParser()
    ap.add_argument("program", choices=sorted(programs))
    ap.add_argument("--setting", choices="abc", default="a")
    ap.add_argument("--duration", type=float, default=480)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tiny", action="store_true", help="very small sizes, for a test without a GPU")
    args = ap.parse_args()
    if not backend.gpu and not args.tiny:
        raise SystemExit("no GPU found; use --tiny to test on a CPU")
    counts = run(programs[args.program], Setting(args.setting, args.tiny), args.duration, backend, args.seed)
    print("DONE", *[f"{k}={n}" for k, n in sorted(counts.items())], flush=True)
