#!/usr/bin/env python3
"""Inference workload for telemetry capture: start ./02_test_model.sh, wait until it
serves, then POST /generate over the demo samples back-to-back for --seconds, then stop.

Each /generate runs base + reference + tuned SmolVLM2 on one NeuronCore. Per-request
latency is appended to the workload log (stdout).

  python telemetry/collect_neuron_telemetry.py --label smolvlm2_256m_vqa_infer -- \
      python telemetry/run_inference_workload.py --seconds 180
"""

import argparse
import json
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=180)
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--max-new-tokens", type=int, default=40)
    ap.add_argument("--ready-timeout", type=float, default=900)
    ap.add_argument("--resident-idle", action="store_true",
                    help="keep the model loaded but send NO requests (negative control)")
    args = ap.parse_args()
    url = f"http://127.0.0.1:{args.port}"

    server = subprocess.Popen([str(ROOT / "02_test_model.sh"), "--port", str(args.port)],
                              cwd=ROOT, start_new_session=True)
    print(f"[infer] server pid {server.pid}", flush=True)
    try:
        t0 = time.time()
        manifest = None
        while time.time() - t0 < args.ready_timeout:
            if server.poll() is not None:
                sys.exit(f"[infer] server exited early rc={server.returncode}")
            try:
                with urllib.request.urlopen(f"{url}/manifest", timeout=2) as r:
                    manifest = json.load(r)
                break
            except (urllib.error.URLError, ConnectionError, TimeoutError):
                time.sleep(1)
        if manifest is None:
            sys.exit("[infer] server never became ready")
        print(f"[infer] ready after {time.time() - t0:.0f}s; driving for {args.seconds:.0f}s", flush=True)

        if args.resident_idle:
            print(f"[infer] resident-idle: holding loaded model for {args.seconds:.0f}s", flush=True)
            time.sleep(args.seconds)
            return
        samples = manifest["samples"]
        n = 0
        t_drive = time.time()
        while time.time() - t_drive < args.seconds:
            s = samples[n % len(samples)]
            body = json.dumps({"file": s["file"], "instruction": s["question"],
                               "max_new_tokens": args.max_new_tokens}).encode()
            req = urllib.request.Request(f"{url}/generate", data=body,
                                         headers={"Content-Type": "application/json"})
            t = time.time()
            with urllib.request.urlopen(req, timeout=300) as r:
                out = json.load(r)
            n += 1
            print(f"[infer] req {n} {s['file']} {time.time() - t:.2f}s "
                  f"{'ERROR ' + out['error'] if out.get('error') else ''}", flush=True)
        print(f"[infer] done: {n} requests in {time.time() - t_drive:.0f}s", flush=True)
    finally:
        if server.poll() is None:
            os.killpg(server.pid, signal.SIGTERM)
            try:
                server.wait(30)
            except subprocess.TimeoutExpired:
                os.killpg(server.pid, signal.SIGKILL)


if __name__ == "__main__":
    main()
