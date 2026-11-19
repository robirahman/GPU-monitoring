"""Shared input policy; read LFS payloads in place on a separate volume.

Set SPAR_LFS_OBJECTS to an objects directory (e.g. /tmp/.../lfs/objects).
Missing payloads are errors: a partial corpus must never look like a full run.
"""
import hashlib
import json
import os
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def filename_workload_label(path):
    p = Path(path)
    if "week4/results/edge_cases/" in str(p) and p.name.endswith("_telemetry.json"):
        return p.stem.removesuffix("_telemetry")
    if re.search(r"week[47]/results/(?:ddp|dataset_scale)/", str(p)):
        return "training_dual_gpu_dp"
    label = re.split(r"_(?:NVIDIA|AMD|Google_TPU)_", p.stem)[0]
    if "week7" in p.parts:
        label = re.sub(r"_[0-9a-f]{6,}$", "", label)
    return label


def pointer(path):
    with Path(path).open("rb") as f:
        head = f.read(1024)
    if not head.startswith(b"version https://git-lfs.github.com/spec/v1\n"):
        return None
    fields = dict(line.split(" ", 1) for line in head.decode().splitlines())
    oid = fields["oid"].removeprefix("sha256:")
    if len(oid) != 64 or any(c not in "0123456789abcdef" for c in oid):
        raise ValueError(f"Invalid LFS oid in {path}")
    return oid, int(fields["size"])


def resolve_payload(path, objects=None):
    path = Path(path)
    ptr = pointer(path)
    if ptr is None:
        return path
    oid, size = ptr
    roots = [Path(objects)] if objects else []
    if not objects and os.environ.get("SPAR_LFS_OBJECTS"):
        roots.append(Path(os.environ["SPAR_LFS_OBJECTS"]))
    roots.append(ROOT / ".git/lfs/objects")
    for root in roots:
        payload = root / oid[:2] / oid[2:4] / oid
        if payload.is_file() and payload.stat().st_size == size:
            return payload
    raise FileNotFoundError(f"LFS payload missing/incomplete: {path} ({oid}, {size} bytes). "
                            "Set SPAR_LFS_OBJECTS to the completed objects directory.")


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for buf in iter(lambda: f.read(1024 * 1024), b""):
            h.update(buf)
    return h.hexdigest()


def quarantined(path):
    return any("quarantine" in part.lower() for part in Path(path).parts)


def data_role(path):
    p = Path(path)
    name = p.name.lower()
    if name.startswith("nic_"):
        return "nic"
    if "sensor_logs" in p.parts or name.endswith("_sensors.parquet"):
        return "physical"
    if "wall_power" in name:
        return "wall_power"
    for role in ("scope", "dcgm", "bmc"):
        if f"_{role}_" in name or name.endswith(f"_{role}.parquet"):
            return role
    return "accelerator"


def accelerator_files(root=ROOT):
    roots = ("data", "week4/data", "week4/results/ddp", "week4/results/dataset_scale",
             "week7/single_gpu_tests/data", "week7/two_gpu_tests/data",
             "week7/edge_cases/data", "week7/results/dataset_scale")
    return sorted(p for sub in roots for p in (Path(root) / sub).rglob("*.parquet")
                  if not quarantined(p) and data_role(p) == "accelerator")


def read_parquet(path, **kwargs):
    return pd.read_parquet(resolve_payload(path), **kwargs)


def apply_quality_exclusions(frame, root=ROOT):
    """Apply reviewed exclusions by physical job identity, preserving raw files."""
    manifest = Path(root) / "data/quality_exclusions.json"
    if not manifest.is_file():
        return frame
    from classifier.multinode_features import assign_stream_and_job_ids
    excluded = {r["job_id"] for r in json.loads(manifest.read_text())["excluded_jobs"]}
    identified = assign_stream_and_job_ids(frame)
    hit = identified.job_id.isin(excluded)
    if hit.any():
        import logging
        logging.getLogger(__name__).warning("Excluded %d rows / %d jobs with failed completion evidence (%s)",
                                            hit.sum(), identified.loc[hit, "job_id"].nunique(), manifest)
    kept = identified.loc[~hit]
    # Resetting the index must not allocate another full telemetry-frame copy.
    kept.reset_index(drop=True, inplace=True)
    return kept


# ── The paper's corpus ────────────────────────────────────────────────────────
#
# arXiv:2606.19262 Table 1 lists nine GPU models over four architecture
# generations, and merges H200 and H200 NVL into a single class. Reproducing a
# published number means scoring THAT corpus, not whatever the frozen tier
# happens to hold: tier A also contains AMD RX 9070 XT, AMD Instinct MI300X VF
# and an `unknown` device -- 406 streams, 21% of the tier -- none of which the
# paper used. Defined here so every evaluation path shares one definition
# rather than each re-deriving it.
PAPER_NINE_GPUS = {
    "GeForce RTX 4050 Laptop GPU": "RTX 4050 Laptop",
    "GeForce RTX 5080": "RTX 5080",
    "GeForce RTX 5090": "RTX 5090",
    "A100-SXM4-40GB": "A100 SXM4 40GB",
    "A100-SXM4-80GB": "A100 SXM4 80GB",
    "H100 80GB HBM3": "H100 80GB",
    "H100 NVL": "H100 NVL",
    "H200": "H200 / H200 NVL",
    "H200 NVL": "H200 / H200 NVL",
    "B200": "B200",
}

_VENDOR_PREFIX = re.compile(r"^(?:NVIDIA|AMD|Google)\s+", re.I)


def paper_gpu_class(gpu_name):
    """Table 1 class for a device string, or None when outside the paper's nine."""
    return PAPER_NINE_GPUS.get(_VENDOR_PREFIX.sub("", str(gpu_name)).strip())


def recollection_substitutions(root=ROOT):
    """``{_mw8 cell: the cell it stands in for}`` from the approved promotions."""
    f = Path(root) / "data/tier_a_recollections.json"
    if not f.is_file():
        return {}
    return {e["cell"]: e["substitutes_cell"]
            for e in json.loads(f.read_text()).get("promoted", [])
            if e.get("substitutes_cell")}


def apply_recollection_substitutions(frame, root=ROOT):
    """Rename approved ``_mw8`` re-runs to the cell they stand in for.

    The published configuration of these cells starves its dataloader, so
    re-running it reproduces the starvation; the re-run raises num_workers
    instead. Promoting it under the ORIGINAL name substitutes for the broken
    run rather than adding a workload -- which is what makes the corrected
    corpus 162 workloads rather than 167, matching the paper's prose.

    The objective is unchanged (every substituted pair routes to ml_training),
    but the telemetry behind these cells no longer matches the published
    workload definition, and the paper has to say so.
    """
    subs = recollection_substitutions(root)
    if not subs or "workload_label" not in frame.columns:
        return frame
    lab = frame["workload_label"].astype(str)
    out = lab.copy()
    for mw8, orig in subs.items():
        hit = lab.eq(mw8) | lab.str.startswith(mw8 + "_")
        if hit.any():
            out = out.where(~hit, lab.str.replace(mw8, orig, regex=False))
    frame = frame.copy()
    frame["workload_label"] = out
    return frame


def restrict_to_paper_corpus(frame, root=ROOT, substitute=True):
    """Restrict to the nine published GPU models and fold in the substitutions.

    Adds a ``paper_gpu`` column naming the Table 1 class, so H200 and H200 NVL
    report as one row the way the paper presents them. The column is
    non-numeric and therefore never reaches ``get_feature_cols``.
    """
    if "gpu_name" not in frame.columns:
        raise KeyError("restrict_to_paper_corpus needs a gpu_name column")
    cls = frame["gpu_name"].map(paper_gpu_class)
    kept = frame.loc[cls.notna()].copy()
    kept["paper_gpu"] = cls.loc[cls.notna()].to_numpy()
    if substitute:
        kept = apply_recollection_substitutions(kept, root)
    kept.reset_index(drop=True, inplace=True)
    return kept
