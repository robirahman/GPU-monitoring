"""Bundle the campaign's NVML files from Google Drive into one archive. Runs in Colab.

    %run bundle_from_drive.py [FOLDER]

Colab's Drive leaves out folders under "Shared with me", so first add a shortcut to
the campaign's `sessions` folder in My Drive (Organize > Add shortcut). FOLDER is that
shortcut, /content/drive/MyDrive/sessions by default. The result is h200_nvml.tgz in
My Drive, with paths sessions/<session>/<run>/c_nvml_*.

A read from Colab's Drive can hang forever, so every file is copied by its own process
with a time limit. Copies are kept in /content/h200_copy: run this again to continue.
"""
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tarfile
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

from google.colab import drive

DRIVE = pathlib.Path("/content/drive")
MINE = DRIVE / "MyDrive"
FOLDER = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else MINE / "sessions"
COPY = pathlib.Path("/content/h200_copy")
LOCAL = pathlib.Path("/content/h200_nvml.tgz")
LIMIT = 45                               # seconds for one Drive operation
ROUNDS = 3


def limited(*command, limit=LIMIT):
    """Run a command on Drive files. Returns its output, or None if it failed or hung."""
    p = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    try:
        out, _ = p.communicate(timeout=limit)
        return out if p.returncode == 0 else None
    except subprocess.TimeoutExpired:
        p.kill()                         # don't wait: a process stuck on Drive may linger
        return None


def whole(path):
    data = path.read_bytes() if path.exists() else b""
    return data[:4] == data[-4:] == b"PAR1" if path.suffix == ".parquet" else bool(data)


def copy(name):
    target = COPY / name
    if whole(target):
        return True
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(f"{time.time_ns()}.part")
    if limited("cp", str(FOLDER / name), str(part)) is not None:
        part.rename(target)
    return whole(target)


def gaps(names):
    """Runs whose numbered pieces don't count up from 0 without a hole."""
    pieces = defaultdict(set)
    for name in names:
        number = re.search(r"c_nvml_(\d+)\.parquet$", name)
        pieces[os.path.dirname(name)].update({int(number[1])} if number else set())
    return sorted(run for run, n in pieces.items() if n != set(range(len(n))) or not n)


if not MINE.is_dir():
    drive.mount(str(DRIVE))
for _ in range(9):                       # a new shortcut can take a minute to appear
    if FOLDER.is_dir():
        break
    print("waiting for", FOLDER, flush=True)
    time.sleep(10)
else:
    raise SystemExit(f"{FOLDER} isn't there. In Drive, add a shortcut to the sessions folder "
                     "in My Drive, using the same account as Colab, then run this again.")

listing = limited("find", "-L", str(FOLDER), "-mindepth", "3", "-maxdepth", "3",
                  "-name", "c_nvml*", "-printf", "%P\\n", limit=600)
if listing is None:
    raise SystemExit("Drive didn't answer. Restart the Colab session, mount Drive, run this again.")
names = sorted(listing.split())
if not names:
    raise SystemExit(f"No c_nvml files under {FOLDER}. Is it the sessions folder?")
print(f"{len(names)} files in {len({os.path.dirname(n) for n in names})} runs", flush=True)

left = names
for attempt in range(ROUNDS):
    shown, failed = time.time(), []
    with ThreadPoolExecutor(8) as pool:
        jobs = {pool.submit(copy, name): name for name in left}
        for n, job in enumerate(as_completed(jobs), 1):
            if not job.result():
                failed.append(jobs[job])
            if time.time() - shown > 15:
                print(f"round {attempt + 1}: {n} of {len(left)} tried, {len(failed)} failed", flush=True)
                shown = time.time()
            if len(failed) >= 40 and len(failed) == n:
                for other in jobs:       # nothing works any more, so stop asking
                    other.cancel()
                break
    left = [name for name in names if not whole(COPY / name)]
    print(f"{len(names) - len(left)} of {len(names)} files copied", flush=True)
    if not left:
        break

for run in gaps(names):
    print("pieces missing from", run)
for name in left[:20]:
    print("LEFT OUT", name)
if len(left) == len(names):
    raise SystemExit("No file could be read, so nothing was saved.")
if left:
    print(f"{len(left)} files are missing. Run this again to fetch only those.")
with tarfile.open(LOCAL, "w:gz") as tar:
    for name in sorted(set(names) - set(left)):
        tar.add(COPY / name, arcname="sessions/" + name)
if limited("cp", str(LOCAL), str(MINE / "h200_nvml.tgz"), limit=300) is None:
    raise SystemExit(f"Couldn't write to My Drive. Download {LOCAL} from Colab's Files panel instead.")
drive.flush_and_unmount()
print(f"saved h200_nvml.tgz to My Drive, {LOCAL.stat().st_size / 1e6:.1f} MB, "
      f"{len(names) - len(left)} of {len(names)} files")
