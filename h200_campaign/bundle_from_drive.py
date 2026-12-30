"""Bundle the campaign's NVML files from Google Drive into one archive. Runs in Colab.

    %run bundle_from_drive.py [FOLDER]

Colab's Drive leaves out folders under "Shared with me", so first add a shortcut to
the campaign's `sessions` folder in My Drive (Organize > Add shortcut). FOLDER is that
shortcut, /content/drive/MyDrive/sessions by default. Only the Drive mount is used,
so there is no separate sign-in. The result is h200_nvml.tgz in My Drive, with paths
sessions/<session>/<run>/c_nvml_*.
"""
import io
import os
import re
import shutil
import sys
import tarfile
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

from google.colab import drive

DRIVE = "/content/drive"
MINE = DRIVE + "/MyDrive"
FOLDER = sys.argv[1] if len(sys.argv) > 1 else MINE + "/sessions"
LOCAL = "/content/h200_nvml.tgz"


def again(action, path, tries=5):
    """Drive sometimes fails for a moment, so try a few times before giving up."""
    for attempt in range(tries):
        try:
            return action(path)
        except OSError:
            if attempt == tries - 1:
                raise
            time.sleep(2 ** attempt)


def look(folder):
    folders, files = [], []
    for entry in os.scandir(folder):
        if entry.is_dir():
            folders.append(entry.path)
        elif entry.name.startswith("c_nvml"):
            files.append(entry.path)
    return folders, files


def read(path):
    with open(path, "rb") as f:
        data = f.read()
    whole = data[:4] == data[-4:] == b"PAR1" if path.endswith(".parquet") else bool(data)
    if not whole:
        raise OSError("incomplete file")
    return data


def fetch(path):
    try:
        return path, again(read, path)
    except OSError as problem:
        return path, problem


def gaps(files):
    """Runs whose numbered pieces don't count up from 0 without a hole."""
    pieces = defaultdict(set)
    for path in files:
        number = re.search(r"c_nvml_(\d+)\.parquet$", path)
        pieces[os.path.dirname(path)].update({int(number[1])} if number else set())
    return sorted(run for run, n in pieces.items() if n != set(range(len(n))) or not n)


if not os.path.isdir(MINE):
    drive.mount(DRIVE)
for _ in range(9):                       # a new shortcut can take a minute to appear
    if os.path.isdir(FOLDER):
        break
    print("waiting for", FOLDER)
    time.sleep(10)
else:
    raise SystemExit(f"{FOLDER} isn't there. In Drive, add a shortcut to the sessions folder "
                     "in My Drive, using the same account as Colab, then run this again.")

files, level, unread = [], [FOLDER], []
with ThreadPoolExecutor(32) as pool:
    while level:
        found = list(pool.map(lambda folder: again(look, folder), level))
        level = [folder for folders, _ in found for folder in folders]
        files += [path for _, some in found for path in some]
    files.sort()
    runs = {os.path.dirname(path) for path in files}
    if not files:
        raise SystemExit(f"No c_nvml files under {FOLDER}. Is it the sessions folder?")
    print(f"{len(files)} files in {len(runs)} runs")
    with tarfile.open(LOCAL, "w:gz") as tar:
        for n, (path, data) in enumerate(pool.map(fetch, files), 1):
            if isinstance(data, OSError):
                unread.append(f"{os.path.relpath(path, FOLDER)}: {data}")
                continue
            info = tarfile.TarInfo("sessions/" + os.path.relpath(path, FOLDER))
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
            if n % 500 == 0:
                print(n, "of", len(files))

for run in gaps(files):
    print("pieces missing from", os.path.relpath(run, FOLDER))
for line in unread:
    print("LEFT OUT", line)
if len(unread) == len(files):
    raise SystemExit("No file could be read, so nothing was saved.")
shutil.copy(LOCAL, MINE + "/h200_nvml.tgz")
drive.flush_and_unmount()
print(f"saved h200_nvml.tgz to My Drive, {os.path.getsize(LOCAL) / 1e6:.1f} MB, "
      f"{len(files) - len(unread)} of {len(files)} files")
