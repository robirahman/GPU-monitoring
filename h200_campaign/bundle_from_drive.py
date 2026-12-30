"""Bundle the campaign's NVML files from a shared Google Drive folder. Runs in Colab.

    %run bundle_from_drive.py SESSIONS_FOLDER_ID

Colab's mounted Drive leaves out folders under "Shared with me", so this reads the
folder by its ID instead. It writes h200_nvml.tgz to My Drive, keeping each file's
path: sessions/<session>/<run>/c_nvml_*.
"""
import io
import os
import shutil
import sys
import tarfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from google.colab import auth, drive
import google.auth
from google.auth.transport.requests import AuthorizedSession

if len(sys.argv) != 2:
    raise SystemExit("Give the ID of the sessions folder.")
SESSIONS = sys.argv[1]
OUT = "/content/drive/MyDrive/h200_nvml.tgz"
API = "https://www.googleapis.com/drive/v3/files"

auth.authenticate_user()
drive.mount("/content/drive")
local = threading.local()

def get(url, **params):
    if not hasattr(local, "s"):
        creds, _ = google.auth.default()
        local.s = AuthorizedSession(creds)
    for attempt in range(5):
        r = local.s.get(url, params=dict(params, supportsAllDrives="true"), timeout=120)
        if r.status_code not in (403, 429, 500, 502, 503, 504):
            break
        time.sleep(2 ** attempt)
    r.raise_for_status()
    return r

def listing(query):
    files, token = [], None
    while True:
        params = dict(q=query + " and trashed = false", pageSize=1000, includeItemsFromAllDrives="true",
                      fields="nextPageToken, files(id, name, parents, size)")
        if token:
            params["pageToken"] = token
        page = get(API, **params).json()
        files += page.get("files", [])
        token = page.get("nextPageToken")
        if not token:
            return files

def inside(folders, extra):
    ids = list(folders)
    groups = [ids[i:i + 40] for i in range(0, len(ids), 40)]
    queries = ["(" + " or ".join(f"'{i}' in parents" for i in g) + ") and " + extra for g in groups]
    with ThreadPoolExecutor(8) as pool:
        return [f for found in pool.map(listing, queries) for f in found]

FOLDER = "mimeType = 'application/vnd.google-apps.folder'"
paths, level = {SESSIONS: "sessions"}, {SESSIONS: "sessions"}
while level:
    level = {f["id"]: paths[f["parents"][0]] + "/" + f["name"] for f in inside(level, FOLDER)}
    paths.update(level)
files = [f for f in inside(paths, "name contains 'c_nvml'") if f["name"].startswith("c_nvml")]
runs = {f["parents"][0] for f in files}
print(f"{len(paths)} folders, {len(files)} files in {len(runs)} runs, "
      f"{sum(int(f['size']) for f in files) / 1e6:.0f} MB")
if not files:
    raise SystemExit("Found no c_nvml files. Check that this Google account can open the sessions folder.")

def fetch(f):
    data = get(f"{API}/{f['id']}", alt="media").content
    if len(data) != int(f["size"]):
        raise IOError(f"{f['name']}: got {len(data)} of {f['size']} bytes")
    return f, data

with tarfile.open("/content/h200_nvml.tgz", "w:gz") as tar, ThreadPoolExecutor(16) as pool:
    for n, (f, data) in enumerate(pool.map(fetch, files), 1):
        info = tarfile.TarInfo(paths[f["parents"][0]] + "/" + f["name"])
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))
        if n % 500 == 0:
            print(n, "of", len(files))

shutil.copy("/content/h200_nvml.tgz", OUT)
drive.flush_and_unmount()
print("saved h200_nvml.tgz to My Drive,", os.path.getsize("/content/h200_nvml.tgz") // 1_000_000, "MB")
