"""Shared pipeline for the NHAI detectors (Model A and Model B): dataset preparation, training, threshold tuning.

The model scripts (train_model_a.py, train_model_b.py) only describe *what* to train in a ModelSpec; everything here is
the same for both. Run folders: every `train` creates its own folder RUNS/model_<x>/<YYYYmmdd-HHMMSS>_<tag>/, so no
run ever overwrites another. `train --run NAME` creates that folder or resumes it if it exists, `train --resume`
continues the newest unfinished run, and `thresholds` reports on the newest finished run unless --run is given.
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
import math
import os
import random
import re
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

WINDOWS = os.name == "nt"
REPO = Path(__file__).resolve().parents[1]
SEED = 0

# --- dataset split (shared by both models) ---
DASHCAM_KINDS = {"ls_frame", "clip", "vlc"}  # NHAI dashcam frames; only these are used for validation
VAL_FRACTION, VAL_MIN_BOXES, VAL_MAX_FRACTION = 0.20, 30, 0.35  # per class: 20%, but >= 30 boxes where possible
MAX_VAL_GROUP_SHARE = 0.02  # a group bigger than 2% of the dashcam pool always goes to train (keeps val diverse)
LS_HASH_DIST, LS_FRAME_WINDOW = 10, 150  # Label Studio frames: same video stretch if pHash <= 10 and |dframe| <= 150
DUP_HASH_DIST = 6  # near-identical frames (any naming scheme) share a group; train images this close to val are dropped
JPEG_QUALITY = 93
# Left out for now (both models) -> grey ignore regions: Raincuts, Damaged_plants, Damaged_high_mast_lights,
# damaged_VMS, missing_plants, faded_PGR, Overhead_damaged_signboards, Overhead_safety_signboard_visibility, Hoardings.
IGNORE_LEFT_OUT = {3, 8, 28, 39, 40, 41, 43, 44, 45}

# --- Windows memory budget (measured on the RTX 4060 laptop). Every DataLoader worker is a spawned process that loads
# its own PyTorch (~2 GB of commit), and on Windows the training process's GPU memory is also charged to system commit.
# Running out of commit (RAM + page file) makes *other* programs fail too, so worker counts are fitted to free memory
# and a watchdog stops the run (resumable) if free memory gets too low.
MAIN_BASE_GB, MAIN_PER_IMAGE_GB, WORKER_COMMIT_GB = 4.0, 1.4, 2.2  # YOLO26-S @1280: main ~ 4.0 + 1.4 * batch GB
SAFETY_GB, GUARD_GB = 1.5, 0.8
# Linux forks workers (shared memory, no per-worker PyTorch copy), so servers/containers can use many more of them.
CPUS = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 4)
TRAIN_WORKERS = 2 if WINDOWS else max(1, min(8, CPUS - 1))
VAL_WORKERS = 0 if WINDOWS else 4
SHM_MIN_GB = 2.0  # Linux workers hand batches over through /dev/shm; Docker's default 64 MB makes them crash
SIZE_COST = {"n": 0.45, "s": 1.0, "m": 2.0, "l": 2.5, "x": 4.0}  # rough activation memory relative to YOLO26-S

HEX_PREFIX = re.compile(r"^[0-9a-f]{8}-")
VLC_TIME = re.compile(r"vlcsnap-(\d{4}-\d{2}-\d{2})-(\d{2})h")
LS_FRAME = re.compile(r"frame_(\d+)")
RUN_STAMP = "%Y%m%d-%H%M%S"


@dataclass
class ModelSpec:
    """Everything that differs between Model A and Model B."""

    key: str  # "a" / "b": run folders live under RUNS/model_<key>/
    title: str
    classes: list[tuple[int, str]]  # (source id in labels.txt, name); list index = class id after prepare
    train_args: dict
    caps: dict[str, int] = field(default_factory=dict)  # train-box caps, enforced by dropping single-class images
    ignore: set[int] = field(default_factory=lambda: set(IGNORE_LEFT_OUT))
    merge: dict[int, int] = field(default_factory=dict)  # source id -> source id
    bg_fraction: float = 0.06
    bg_only_empty: bool = False  # background frames only from images whose label file is empty (fully checked)
    val_needs_label: bool = False  # val keeps only frames with >= 1 box of this model or an empty label file
    rfs_t: float = 0.08  # repeat factor r_c = clip(sqrt(t / f_c), 1, rfs_max); f_c = share of train images with c
    rfs_max: float = 3.0
    max_side: int = 1280  # prepared images are shrunk to this long side (INTER_AREA)
    default_size: str = "s"  # YOLO26 size
    default_epochs: int = 60
    batch_for_gpu: Callable[[float, str], int] | None = None  # (GPU GiB, size) -> batch; None = memory formula
    data_env: tuple[str, ...] = ()  # environment variables for --data, first one set wins
    work_env: tuple[str, ...] = ()  # environment variables for --work, first one set wins
    work_windows: str = r"D:\NHAI_Work"
    work_linux: str = str(REPO / "work")
    targets: tuple[float, ...] = (0.6,)
    notes: str = ""

    @property
    def names(self) -> list[str]:
        return [n for _, n in self.classes]

    @property
    def imgsz(self) -> int:
        return int(self.train_args["imgsz"])


# ======================================================================================================================
# Small helpers
# ======================================================================================================================
def kind_and_key(stem: str) -> tuple[str, str | None]:
    """Classify an NHAI file name and return its grouping key (None = group by pHash + frame number)."""
    s = HEX_PREFIX.sub("", stem)
    if ".rf." in s:  # Roboflow export: augmented copies share the part before '.rf.'
        return "rf", "rf:" + s.split(".rf.")[0]
    m = VLC_TIME.search(s)
    if m:  # VLC grabs taken in the same hour come from the same viewing session
        return "vlc", f"vlc:{m[1]}_{m[2]}"
    if LS_FRAME.fullmatch(s):  # Label Studio frame: '<task hash>-frame_N', no video id
        return "ls_frame", None
    if "_frame_" in s:  # named clip, e.g. 0000236_EV20260424_182149_F_frame_6
        return "clip", "clip:" + s.rsplit("_frame_", 1)[0]
    return "other", "other:" + re.sub(r"\d+", "#", s)


def read_labels(path: Path) -> list[tuple[int, float, float, float, float]]:
    """Read a YOLO label file; polygons become their bounding box; boxes are clipped to the image; exact dups dropped."""
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except FileNotFoundError:
        return []
    out = {}
    for line in lines:
        p = line.split()
        if len(p) < 5:
            continue
        try:
            c, v = int(float(p[0])), [float(x) for x in p[1:]]
        except ValueError:
            continue
        if len(v) == 4:
            xc, yc, w, h = v
            x1, y1, x2, y2 = xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2
        elif len(v) >= 6 and len(v) % 2 == 0:
            x1, x2, y1, y2 = min(v[0::2]), max(v[0::2]), min(v[1::2]), max(v[1::2])
        else:
            continue
        x1, y1, x2, y2 = max(0.0, x1), max(0.0, y1), min(1.0, x2), min(1.0, y2)
        if x2 - x1 < 1e-4 or y2 - y1 < 1e-4:
            continue
        box = (c, round((x1 + x2) / 2, 6), round((y1 + y2) / 2, 6), round(x2 - x1, 6), round(y2 - y1, 6))
        out[box] = None
    return list(out)


class DSU:
    def __init__(self, n: int):
        self.p = list(range(n))

    def find(self, x: int) -> int:
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[ra] = rb


def link_by_hash(dsu: DSU, idx: np.ndarray, hashes: np.ndarray, max_dist: int, frames=None, window=None) -> int:
    """Union every pair in idx whose pHash distance is <= max_dist (and |frame diff| <= window if given)."""
    if len(idx) < 2:
        return 0
    h, n = hashes[idx], 0
    f = None if frames is None else frames[idx].astype(np.int32)
    for s in range(0, len(idx), 1024):
        ok = np.bitwise_count(h[s:s + 1024, None] ^ h[None, :]) <= max_dist
        if f is not None:
            ok &= np.abs(f[s:s + 1024, None] - f[None, :]) <= window
        a, b = np.nonzero(ok)
        a += s
        keep = a < b
        for x, y in zip(idx[a[keep]], idx[b[keep]]):
            dsu.union(int(x), int(y))
            n += 1
    return n


def min_hash_dist(query: np.ndarray, ref: np.ndarray) -> np.ndarray:
    out = np.full(len(query), 64, dtype=np.int32)
    if len(ref) == 0:
        return out
    for s in range(0, len(query), 1024):
        out[s:s + 1024] = np.bitwise_count(query[s:s + 1024, None] ^ ref[None, :]).min(1)
    return out


def write_image(job: tuple) -> str | None:
    """Worker: paint ignore regions grey (except where they overlap kept boxes), shrink to max_side, save as JPEG."""
    src, dst, ignore, keep, max_side, quality, overwrite = job
    dst = Path(dst)
    if dst.exists() and not overwrite:
        return None
    im = cv2.imdecode(np.fromfile(src, np.uint8), cv2.IMREAD_COLOR)
    if im is None:
        return f"unreadable: {src}"
    h, w = im.shape[:2]
    if ignore:
        def px(b):
            xc, yc, bw, bh = b
            return (max(0, int((xc - bw / 2) * w)), max(0, int((yc - bh / 2) * h)),
                    min(w, math.ceil((xc + bw / 2) * w)), min(h, math.ceil((yc + bh / 2) * h)))
        mask = np.zeros((h, w), bool)
        for b in ignore:
            x1, y1, x2, y2 = px(b)
            mask[y1:y2, x1:x2] = True
        for b in keep:
            x1, y1, x2, y2 = px(b)
            mask[y1:y2, x1:x2] = False
        im[mask] = 114
    r = max_side / max(h, w)
    if r < 1:
        im = cv2.resize(im, (round(w * r), round(h * r)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        return f"encode failed: {src}"
    tmp = dst.with_suffix(".tmp")
    buf.tofile(str(tmp))
    os.replace(tmp, dst)
    return None


def table(rows: list[list], header: list[str]) -> str:
    cols = list(zip(header, *rows))
    widths = [max(len(str(x)) for x in col) for col in cols]
    fmt = lambda r: "  ".join(str(x).rjust(wd) if i else str(x).ljust(wd) for i, (x, wd) in enumerate(zip(r, widths)))
    return "\n".join([fmt(header), fmt(["-" * wd for wd in widths])] + [fmt(r) for r in rows])


# ======================================================================================================================
# Memory, GPU and data-loader helpers
# ======================================================================================================================
def commit_gb() -> tuple[float, float] | None:
    """(available, limit) Windows commit memory in GB (RAM + page file); None on other systems."""
    if os.name != "nt":
        return None
    import ctypes

    class MemoryStatus(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong)] + [
            (n, ctypes.c_ulonglong) for n in ("total_phys", "avail_phys", "total_commit", "avail_commit",
                                              "total_virtual", "avail_virtual", "avail_ext_virtual")]

    m = MemoryStatus()
    m.dwLength = ctypes.sizeof(MemoryStatus)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.avail_commit / 2**30, m.total_commit / 2**30


def commit_gb_own() -> float:
    """Private (committed) memory of this process in GB."""
    import psutil  # installed with ultralytics

    return psutil.Process().memory_info().private / 2**30


def fit_workers(train_workers: int, val_workers: int, batch: int, image_cost: float = 1.0,
                inference: bool = False) -> tuple[int, int]:
    """Windows: lower the worker counts so the run fits in the commit memory that is free now; exit if it cannot fit.

    image_cost scales the per-image memory relative to YOLO26-S at 1280 px (bigger model / input -> more)."""
    mem = commit_gb()
    if mem is None:
        return train_workers, val_workers
    free, limit = mem
    main = MAIN_BASE_GB + MAIN_PER_IMAGE_GB * batch * image_cost * (0.3 if inference else 1.0)
    if "torch" in sys.modules:  # this process already holds its PyTorch libraries (and maybe GPU memory)
        free += commit_gb_own()
    spare = free - main - SAFETY_GB
    if spare < 0 and inference:
        print(f"[memory] only {free:.1f} GB commit free; validating without data workers", flush=True)
        return 0, 0
    if spare < 0:
        sys.exit(
            f"[memory] Only {free:.1f} GB of {limit:.1f} GB commit memory (RAM + page file) is free. Batch {batch} needs "
            f"~{main + SAFETY_GB:.1f} GB with no data workers and ~{main + SAFETY_GB + WORKER_COMMIT_GB:.1f} GB with 1. "
            "Close Chrome/Discord etc., enlarge the page file, or lower --batch.")
    slots = int(spare // WORKER_COMMIT_GB)
    train_w = min(train_workers, slots)
    val_w = min(val_workers, slots - train_w)
    note = "" if (train_w, val_w) == (train_workers, val_workers) else " (reduced to fit; close apps to get more)"
    if train_w == 0 and train_workers > 0:
        note += "; images load in the main process, so training is slower"
    print(f"[memory] {free:.1f} GB of {limit:.1f} GB commit free, ~{main:.1f} GB for the main process -> "
          f"{train_w} train + {val_w} val workers{note}", flush=True)
    return train_w, val_w


def add_memory_guard(model) -> None:
    """Windows watchdog: end the run before commit memory runs out (which would make other programs crash).

    Polls twice a second in a background thread, so it also covers validation and data loading. Each epoch end logs
    the lowest free commit seen, which shows how much room is left for more workers or a bigger batch.
    """
    if commit_gb() is None:
        return
    import threading

    state = {"low": commit_gb()[0]}

    def watch():
        while True:
            free = commit_gb()[0]
            state["low"] = min(state["low"], free)
            if free < GUARD_GB:
                print(f"\n[memory] only {free:.2f} GB commit memory left; stopping so other programs keep working. "
                      "last.pt holds the last finished epoch: close some apps (or lower --workers/--batch) and run "
                      "`train --resume` to continue.", flush=True)
                os._exit(3)
            time.sleep(0.5)

    threading.Thread(target=watch, daemon=True, name="memory-guard").start()

    def report(_):
        print(f"\n[memory] lowest free commit this epoch: {state['low']:.1f} GB", flush=True)
        state["low"] = commit_gb()[0]

    model.add_callback("on_train_epoch_end", report)


def check_shm(workers: int) -> int:
    """Linux: data workers need a big enough /dev/shm; fall back to in-process loading if it is tiny."""
    if WINDOWS or workers == 0:
        return workers
    try:
        total = shutil.disk_usage("/dev/shm").total / 2**30
    except OSError:
        return workers
    if total >= SHM_MIN_GB:
        return workers
    print(f"[memory] /dev/shm is only {total * 1024:.0f} MB; data workers would crash ('bus error'). Start the "
          "container with --shm-size=16g (or --ipc=host) to use workers. Loading data in the main process for now, "
          "which is much slower.", flush=True)
    return 0


def gpu_memory_gib() -> float | None:
    import subprocess

    gpu = (os.environ.get("CUDA_VISIBLE_DEVICES") or "0").split(",")[0].strip()
    try:
        out = subprocess.run(["nvidia-smi", "-i", gpu if gpu.isdigit() else "0", "--query-gpu=memory.total",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30).stdout
        return int(out.split()[0]) / 1024
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


def image_cost(size: str, imgsz: int) -> float:
    """Per-image training memory relative to YOLO26-S at 1280 px (measured: ~1.3 GB/image incl. the assigner)."""
    return SIZE_COST.get(size, 2.0) * (imgsz / 1280) ** 2


def auto_batch(spec: ModelSpec, size: str, imgsz: int) -> int:
    gib = gpu_memory_gib()
    if gib is None:
        print("[train] could not read GPU memory with nvidia-smi; using batch 4 (set --batch to change)")
        return 4
    if spec.batch_for_gpu:
        batch = spec.batch_for_gpu(gib, size)
    else:  # leave ~2.5 GiB for CUDA context, cuDNN workspace and images with many boxes
        batch = max(1, min(16, int((gib - 2.5) / (1.3 * image_cost(size, imgsz)))))
    print(f"[train] GPU memory {gib:.0f} GB -> batch {batch} for YOLO26-{size.upper()} at {imgsz} px "
          "(override with --batch)", flush=True)
    return batch


def make_trainer(val_workers: int):
    """DetectionTrainer whose validation loader uses `val_workers` processes (Ultralytics: 2x the train workers) and
    the train batch size (Ultralytics: 2x), which keeps the memory peak at each epoch's validation low."""
    from ultralytics.data import build_dataloader
    from ultralytics.models.yolo.detect import DetectionTrainer

    class NHAITrainer(DetectionTrainer):
        def get_dataloader(self, dataset_path, batch_size=16, rank=0, mode="train"):
            if mode == "train":
                return super().get_dataloader(dataset_path, batch_size, rank, mode)
            batch_size = max(1, batch_size // 2)  # the trainer asks for 2x the train batch
            dataset = self.build_dataset(dataset_path, mode, batch_size)
            return build_dataloader(dataset, batch=batch_size, workers=val_workers, shuffle=False, rank=rank,
                                    device=self.device)

    return NHAITrainer


# ======================================================================================================================
# Prepared dataset <-> Ultralytics dataset file
# ======================================================================================================================
def data_class_names(spec: ModelSpec, data: Path) -> list[str]:
    """Class names of a prepared folder: classes.json (written by prepare) or, for older folders, the spec."""
    f = data / "classes.json"
    return json.loads(f.read_text(encoding="utf-8"))["names"] if f.is_file() else spec.names


def write_dataset_yaml(spec: ModelSpec, data: Path, out_dir: Path, smoke: bool) -> Path:
    """Write the Ultralytics dataset file for the prepared folder `data` into out_dir and return its path.

    Nothing is written into `data`, so it can live anywhere (read-only mounts too). List entries written by `prepare`
    are relative ('./images/train/x.jpg', resolved against the list file's folder). Lists holding absolute paths from
    another machine (e.g. D:\\NHAI_ModelB\\data\\images\\train\\x.jpg) are re-rooted at `data` into out_dir.
    """
    if not (data / "train.txt").is_file():
        sys.exit(f"[data] {data / 'train.txt'} not found. --data (or {'/'.join(spec.data_env) or 'NHAI_DATA'}) must "
                 f"point at the prepared {spec.title} folder that holds train.txt, val.txt, images/ and labels/.")
    out_dir.mkdir(parents=True, exist_ok=True)
    lists = {}
    for name in ("train.txt", "val.txt", "val_smoke.txt"):
        f = data / name
        if not f.is_file():
            continue
        lines = [x.strip() for x in f.read_text(encoding="utf-8").splitlines() if x.strip()]
        if all(x.startswith("./") for x in lines):
            lists[name] = f
            continue
        fixed = []
        for x in lines:
            p = x.replace("\\", "/")
            k = p.rfind("/images/")
            if k < 0:
                sys.exit(f"[data] cannot re-root entry '{x}' in {f}")
            fixed.append((data / p[k + 1:]).as_posix())
        lists[name] = out_dir / name
        lists[name].write_text("\n".join(fixed) + "\n", encoding="utf-8", newline="\n")
        print(f"[data] {name}: re-rooted {len(fixed)} absolute paths at {data}")
    val_name = "val_smoke.txt" if smoke else "val.txt"
    for name in ("train.txt", val_name):  # catch an incomplete copy now rather than mid-run
        if name not in lists:
            sys.exit(f"[data] {data / name} is missing")
        first = lists[name].read_text(encoding="utf-8").splitlines()[0]
        img = (lists[name].parent / first[2:]) if first.startswith("./") else Path(first)
        label = data / "labels" / img.parent.name / f"{img.stem}.txt"
        for f in (img, label):
            if not f.is_file():
                sys.exit(f"[data] {f} is missing: copy the whole prepared folder (images/ and labels/).")
    names = data_class_names(spec, data)
    names_yaml = "".join(f"  {k}: {n}\n" for k, n in enumerate(names))
    out = out_dir / "dataset.yaml"
    out.write_text(f"path: {data.as_posix()}\ntrain: {lists['train.txt'].as_posix()}\n"
                   f"val: {lists[val_name].as_posix()}\nnc: {len(names)}\nnames:\n{names_yaml}",
                   encoding="utf-8", newline="\n")
    print(f"[data] dataset {data} -> {out}", flush=True)
    return out


# ======================================================================================================================
# Run folders
# ======================================================================================================================
def runs_root(spec: ModelSpec, a: argparse.Namespace) -> Path:
    return a.runs / f"model_{spec.key}"


def resolve_run(spec: ModelSpec, a: argparse.Namespace, name: str) -> Path:
    """A run given as a folder name (under RUNS/model_<x>/) or as a path."""
    p = Path(name).expanduser()
    if p.is_absolute() or os.sep in name or "/" in name or p.exists():
        return p.resolve()
    return runs_root(spec, a) / name


def list_runs(spec: ModelSpec, a: argparse.Namespace, smoke: bool) -> list[Path]:
    root = runs_root(spec, a)
    if not root.is_dir():
        return []
    runs = [p for p in root.iterdir() if p.is_dir() and (p / "run_config.json").is_file()
            and p.name.endswith("_smoke") == smoke]
    return sorted(runs, key=lambda p: p.name)


def run_state(run: Path) -> str:
    """'new' (no checkpoint yet), 'running' (resumable last.pt) or 'finished'."""
    last = run / "weights" / "last.pt"
    if not last.is_file():
        return "new"
    import torch

    try:
        epoch = torch.load(last, map_location="cpu", weights_only=False).get("epoch", -1)
    except Exception as e:  # a checkpoint cut off mid-write by a crash
        print(f"[train] could not read {last} ({type(e).__name__}); treating the run as resumable from scratch")
        return "new"
    return "running" if epoch >= 0 else "finished"


# ======================================================================================================================
# Stage 1: prepare
# ======================================================================================================================
def parse_merge(spec: ModelSpec, text: str | None) -> dict[int, int]:
    """'small_potholes=Potholes,Alligator_cracks=Cracks' -> {38: 0, 42: 1} (source ids)."""
    merge = dict(spec.merge)
    if not text:
        return merge
    by_name = {n.lower(): s for s, n in spec.classes}
    for part in text.split(","):
        if not part.strip():
            continue
        if "=" not in part:
            sys.exit(f"[prepare] --merge entries look like FROM=INTO, got '{part}'")
        a, b = (x.strip().lower() for x in part.split("=", 1))
        if a not in by_name or b not in by_name:
            sys.exit(f"[prepare] unknown class in --merge '{part}'. Classes: {', '.join(spec.names)}")
        merge[by_name[a]] = by_name[b]
    return merge


def prepare(spec: ModelSpec, src: Path | None, data: Path, rebuild: bool, merge_text: str | None = None) -> None:
    if src is None or not (src / "metadata" / "image_index.csv").is_file():
        sys.exit(f"[prepare] master dataset not found at {src}. Pass --src (or set NHAI_SRC) to the "
                 "NHAI_Master_Dataset folder that holds metadata/image_index.csv, images/ and labels/.")
    t0 = time.time()
    data.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    merge = parse_merge(spec, merge_text)
    ignore_ids = spec.ignore - set(merge)
    classes = [(s, n) for s, n in spec.classes if s not in merge]
    names = [n for _, n in classes]
    to_new = {s: i for i, (s, _) in enumerate(classes)}
    for s, t in merge.items():
        to_new[s] = to_new[t]
    nc = len(classes)

    cfg_fp = {"IGNORE": sorted(ignore_ids), "MERGE": {str(k): v for k, v in merge.items()},
              "MAX_SIDE": spec.max_side, "JPEG_QUALITY": JPEG_QUALITY, "CLASSES": names,
              "BG_ONLY_EMPTY": spec.bg_only_empty, "VAL_NEEDS_LABEL": spec.val_needs_label}
    fp_file = data / "prepare_config.json"
    if fp_file.exists() and not rebuild:
        old = json.loads(fp_file.read_text())
        diff = [k for k in cfg_fp if k in old and json.dumps(old[k]) != json.dumps(cfg_fp[k])]
        if diff:
            sys.exit(f"{data} was built with different settings ({', '.join(diff)}). Re-run with --rebuild "
                     "(or use another --data folder).")

    # --- index + labels ---
    with open(src / "metadata" / "image_index.csv", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    ext_hash = {}  # public images' pHashes, keyed by their original (Windows) path as stored in image_index.csv
    with open(src / "metadata" / "hashes" / "external.csv", encoding="utf-8") as fh:
        for path, ph, *_ in csv.reader(fh):
            if not ph.startswith("ERROR"):
                ext_hash[path] = ph
    with ThreadPoolExecutor(16) as ex:
        labels = list(ex.map(lambda r: read_labels(src / r["label"]), rows))

    recs = []
    for r, boxes in zip(rows, labels):
        keep, ign = [], []
        for c, *b in boxes:
            if c in to_new:
                keep.append((to_new[c], *b))
            elif c in ignore_ids:
                ign.append(tuple(b))
        stem = Path(r["image"]).stem
        kind, key = kind_and_key(stem) if r["subset"] == "nhai" else ("public", None)
        ph = r["phash"] or ext_hash.get(r["original_path"], "")
        recs.append(dict(img=str(src / r["image"]), stem=stem, subset=r["subset"], kind=kind, key=key,
                         phash=int(ph, 16) if ph else None, keep=keep, ign=ign, empty=not boxes))
    print(f"[prepare] {spec.title}: {nc} classes, {len(recs)} images indexed, labels read in {time.time() - t0:.0f}s")

    # --- clip groups for NHAI ---
    nh = np.array([i for i, r in enumerate(recs) if r["subset"] == "nhai"])
    hashes = np.array([recs[i]["phash"] or 0 for i in range(len(recs))], dtype=np.uint64)
    dsu = DSU(len(recs))
    first: dict[str, int] = {}
    for i in nh:  # name keys only for dashcam kinds; rf/other are train-only and their loose keys chain unrelated frames
        if recs[i]["key"] and recs[i]["kind"] in DASHCAM_KINDS:
            dsu.union(int(i), first.setdefault(recs[i]["key"], int(i)))
    frames = np.zeros(len(recs), dtype=np.int64)
    ls = np.array([i for i in nh if recs[i]["kind"] == "ls_frame"], dtype=np.int64)
    for i in ls:
        frames[i] = int(LS_FRAME.search(HEX_PREFIX.sub("", recs[i]["stem"]))[1])
    n_ls = link_by_hash(dsu, ls, hashes, LS_HASH_DIST, frames, LS_FRAME_WINDOW)
    n_dup = link_by_hash(dsu, nh, hashes, DUP_HASH_DIST)
    root = {int(i): dsu.find(int(i)) for i in nh}
    members = collections.defaultdict(list)
    for i, g in root.items():
        members[g].append(i)
    sizes = sorted((len(v) for v in members.values()), reverse=True)
    print(f"[prepare] {len(members)} NHAI groups (links: {n_ls} Label Studio, {n_dup} near-duplicate); "
          f"largest {sizes[:5]}")

    # --- class-stratified group split (validation = dashcam frames only) ---
    gids = list(members)
    vec = np.zeros((len(gids), nc), dtype=np.int64)
    nimg = np.zeros(len(gids), dtype=np.int64)
    for k, g in enumerate(gids):
        for i in members[g]:
            if recs[i]["kind"] in DASHCAM_KINDS:
                nimg[k] += 1
                for b in recs[i]["keep"]:
                    vec[k, b[0]] += 1
    total = vec.sum(0)
    target = np.minimum(np.maximum(VAL_FRACTION * total, VAL_MIN_BOXES), VAL_MAX_FRACTION * total)
    inv_t = np.divide(1.0, target, out=np.zeros(nc), where=target > 0)
    big = nimg > MAX_VAL_GROUP_SHARE * nimg.sum()
    rarity = [min((total[c] for c in np.nonzero(vec[k])[0]), default=10**9) for k in range(len(gids))]
    order = sorted(range(len(gids)), key=lambda k: (rarity[k], rng.random()))
    have = np.zeros(nc)
    val_g = set()
    for k in order:
        if big[k] or nimg[k] == 0:
            continue
        if vec[k].sum() == 0:  # background-only group: random 20%
            if rng.random() < VAL_FRACTION:
                val_g.add(k)
            continue
        need = np.maximum(target - have, 0)
        gain = (np.minimum(vec[k], need) * inv_t).sum()
        over = (np.maximum(vec[k] - need, 0) * inv_t).sum()
        if gain > over:
            val_g.add(k)
            have += vec[k]
    val_root = {gids[k] for k in val_g}

    split = {}
    for i in nh:
        i = int(i)
        if root[i] in val_root:
            if recs[i]["kind"] not in DASHCAM_KINDS:
                split[i] = "drop_val_group"
            elif spec.val_needs_label and not recs[i]["keep"] and not recs[i]["empty"]:
                # labelled only for other classes: this model's classes were never annotated on it
                split[i] = "val_not_annotated_for_model"
            else:
                split[i] = "val"
        else:
            split[i] = "train"
    val_idx = [i for i, s in split.items() if s == "val"]
    val_hash = hashes[[i for i, s in split.items() if s.startswith("val")]]  # keep all val-group frames out of train

    # --- train candidates: NHAI train groups + public, minus anything near a val frame ---
    cand = [i for i, s in split.items() if s == "train"] + [i for i, r in enumerate(recs) if r["subset"] == "public"]
    with_hash = [i for i in cand if recs[i]["phash"] is not None]
    near = min_hash_dist(hashes[with_hash], val_hash) <= DUP_HASH_DIST
    for i, bad in zip(with_hash, near):
        if bad:
            split[i] = "drop_near_val"
    for i in cand:
        split.setdefault(i, "train")
    print(f"[prepare] dropped {int(near.sum())} train candidates within pHash {DUP_HASH_DIST} of a val frame")

    train_lab = [i for i in cand if split[i] == "train" and recs[i]["keep"]]
    bg_pool = [i for i in cand if split[i] == "train" and not recs[i]["keep"] and recs[i]["kind"] in DASHCAM_KINDS
               and (recs[i]["empty"] or not spec.bg_only_empty)]
    for i in cand:
        if split[i] == "train" and not recs[i]["keep"]:
            split[i] = "unused_no_boxes_for_model"

    # --- cap head classes by removing single-class images ---
    for cname, cap in spec.caps.items():
        if cname not in names:
            continue
        c = names.index(cname)
        count = sum(sum(b[0] == c for b in recs[i]["keep"]) for i in train_lab)
        only = [i for i in train_lab if all(b[0] == c for b in recs[i]["keep"])]
        rng.shuffle(only)
        removed = set()
        for i in only:
            if count <= cap:
                break
            removed.add(i)
            count -= len(recs[i]["keep"])
        for i in removed:
            split[i] = f"capped_{cname}"
        train_lab = [i for i in train_lab if i not in removed]
        print(f"[prepare] cap {cname}: removed {len(removed)} single-class images, {count} train boxes left")

    # --- background frames: true empty labels first, then (if allowed) frames with only other classes ---
    n_bg = round(spec.bg_fraction / (1 - spec.bg_fraction) * len(train_lab))
    rng.shuffle(bg_pool)
    bg_pool.sort(key=lambda i: not recs[i]["empty"])
    bg = bg_pool[:n_bg]
    for i in bg:
        split[i] = "train"

    # --- Repeat Factor Sampling ---
    train_all = train_lab + bg
    img_freq = np.zeros(nc)
    for i in train_lab:
        for c in {b[0] for b in recs[i]["keep"]}:
            img_freq[c] += 1
    f_c = img_freq / len(train_all)
    r_c = np.clip(np.sqrt(spec.rfs_t / np.maximum(f_c, 1e-9)), 1.0, spec.rfs_max)
    repeats = {}
    for i in train_all:
        r = max((r_c[b[0]] for b in recs[i]["keep"]), default=1.0)
        repeats[i] = int(r) + (rng.random() < r - int(r))

    # --- output names, disk check, write ---
    out_name, used = {}, set()
    for i in train_all + val_idx:
        stem = recs[i]["stem"]
        name, k = stem, 1
        while name.lower() in used:
            name, k = f"{stem}__{k}", k + 1
        used.add(name.lower())
        out_name[i] = name
    need_gb = 0.3 * (spec.max_side / 1280) ** 2 * len(out_name) / 1024
    free_gb = shutil.disk_usage(data).free / 1024**3
    if free_gb < need_gb + 3:
        sys.exit(f"Need ~{need_gb:.0f} GB free for {data}, have {free_gb:.0f} GB")

    jobs = []
    for sub, idx in (("train", train_all), ("val", val_idx)):
        (data / "images" / sub).mkdir(parents=True, exist_ok=True)
        (data / "labels" / sub).mkdir(parents=True, exist_ok=True)
        for tmp in (data / "images" / sub).glob("*.tmp"):  # left by an interrupted run of this script
            tmp.unlink()
        for i in idx:
            r = recs[i]
            lines = [f"{b[0]} {b[1]:.6f} {b[2]:.6f} {b[3]:.6f} {b[4]:.6f}" for b in r["keep"]]
            (data / "labels" / sub / f"{out_name[i]}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
            jobs.append((r["img"], str(data / "images" / sub / f"{out_name[i]}.jpg"), r["ign"],
                         [b[1:] for b in r["keep"]], spec.max_side, JPEG_QUALITY, rebuild))
    for cache in (data / "labels").glob("*.cache"):  # label contents may have changed; force Ultralytics to rescan
        cache.unlink()
    wanted = {Path(j[1]).stem.lower() for j in jobs}  # remove this script's own outputs from an earlier, different split
    train_names = {out_name[i].lower() for i in train_all}
    n_stale = 0
    for sub in ("train", "val"):
        for d, ext in ((data / "images" / sub, ".jpg"), (data / "labels" / sub, ".txt")):
            for f in d.glob(f"*{ext}"):
                if f.stem.lower() not in wanted or (sub == "train") != (f.stem.lower() in train_names):
                    f.unlink()
                    n_stale += 1
    if n_stale:
        print(f"[prepare] removed {n_stale} stale files from an earlier split")
    errors = []
    t1 = time.time()
    with ProcessPoolExecutor(max_workers=min(12, os.cpu_count() or 4)) as ex:
        for n, err in enumerate(ex.map(write_image, jobs, chunksize=16), 1):
            if err:
                errors.append(err)
            if n % 2000 == 0 or n == len(jobs):
                print(f"[prepare] images {n}/{len(jobs)} ({time.time() - t1:.0f}s)", flush=True)
    bad_names = {Path(e.split(": ", 1)[1]).stem for e in errors}
    if errors:
        print(f"[prepare] {len(errors)} images could not be read and are skipped, e.g. {errors[:3]}")

    def ok(i):
        return recs[i]["stem"] not in bad_names

    # list entries are relative ('./' = folder of the list file, resolved by Ultralytics), so data/ can be moved
    train_list = [f"./images/train/{out_name[i]}.jpg" for i in train_all if ok(i) for _ in range(repeats[i])]
    rng.shuffle(train_list)
    val_list = [f"./images/val/{out_name[i]}.jpg" for i in val_idx if ok(i)]
    (data / "train.txt").write_text("\n".join(train_list) + "\n", newline="\n")
    (data / "val.txt").write_text("\n".join(val_list) + "\n", newline="\n")
    smoke_val = sorted(val_list, key=lambda _: rng.random())[:300]
    (data / "val_smoke.txt").write_text("\n".join(smoke_val) + "\n", newline="\n")
    (data / "classes.json").write_text(json.dumps({"model": spec.key, "names": names,
                                                   "source_ids": [s for s, _ in classes],
                                                   "merge": {str(k): v for k, v in merge.items()}}, indent=2))
    fp_file.write_text(json.dumps(cfg_fp))

    with open(data / "split.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["image", "subset", "kind", "group", "split", "boxes", "ignored_boxes", "repeats"])
        for i, r in enumerate(recs):
            wr.writerow([r["img"], r["subset"], r["kind"], root.get(i, ""), split.get(i, "unused_no_boxes_for_model"),
                         len(r["keep"]), len(r["ign"]), repeats.get(i, 0)])

    # --- report ---
    def counts(idx, rep=None):
        b, im = np.zeros(nc, int), np.zeros(nc, int)
        for i in idx:
            m = rep[i] if rep else 1
            for c in [x[0] for x in recs[i]["keep"]]:
                b[c] += m
            for c in {x[0] for x in recs[i]["keep"]}:
                im[c] += m
        return b, im

    tb, ti = counts(train_lab)
    eb, _ = counts(train_lab, repeats)
    vb, vi = counts(val_idx)
    db, _ = counts([i for i in train_lab if recs[i]["kind"] in DASHCAM_KINDS])
    rows_out = [[f"{k:2d} {n}", tb[k], db[k], ti[k], f"{r_c[k]:.2f}", eb[k], vb[k], vi[k],
                 "" if vb[k] >= VAL_MIN_BOXES else "low-confidence"] for k, n in enumerate(names)]
    report = table(rows_out, ["class", "train_boxes", "dashcam", "train_imgs", "rfs", "eff_boxes", "val_boxes",
                              "val_imgs", "note"])
    status = collections.Counter(split.values())
    summary = (f"{spec.title}\ntrain images: {len(train_lab)} labelled + {len(bg)} background = {len(train_all)} unique, "
               f"{len(train_list)} per epoch with RFS\nval images: {len(val_list)} (NHAI dashcam only)\n"
               f"merged classes: {', '.join(f'{spec.names[[s for s, _ in spec.classes].index(k)]}->'
                                            f'{spec.names[[s for s, _ in spec.classes].index(v)]}' for k, v in merge.items())
                                   or 'none'}\nstatus counts: {dict(status)}\n")
    (data / "prepare_report.txt").write_text(summary + "\n" + report + "\n")
    print(summary + "\n" + report)
    print(f"[prepare] done in {(time.time() - t0) / 60:.1f} min -> {data}")


# ======================================================================================================================
# Stage 2: train
# ======================================================================================================================
def resolve_weights(a: argparse.Namespace, size: str) -> str:
    """--weights as given (path or URL), or the Objects365-pretrained YOLO26 of --size, downloaded into WORK/weights."""
    w = a.weights or f"yolo26{size}-objv1-150.pt"
    if "://" in w:
        return w
    p = Path(w).expanduser()
    if p.exists() or p.parent != Path("."):
        return str(p)
    (a.work / "weights").mkdir(parents=True, exist_ok=True)
    return str(a.work / "weights" / p.name)


def train(spec: ModelSpec, a: argparse.Namespace) -> None:
    root = runs_root(spec, a)
    if a.run:
        run = resolve_run(spec, a, a.run)
    elif a.resume:
        open_runs = [r for r in list_runs(spec, a, a.smoke) if run_state(r) != "finished"]
        if not open_runs:
            sys.exit(f"[train] no unfinished run under {root} to resume. Start a new one with `train`.")
        run = open_runs[-1]
    else:
        size = a.size or spec.default_size
        tag = f"y26{size}_{a.imgsz or spec.imgsz}" + ("_smoke" if a.smoke else "")
        run = root / f"{time.strftime(RUN_STAMP)}_{tag}"

    cfg_file = run / "run_config.json"
    legacy = not cfg_file.is_file() and (run / "weights" / "last.pt").is_file()
    if legacy:  # a run folder made by the older single-folder script: rebuild its settings from Ultralytics' args.yaml
        import yaml as pyyaml  # PyYAML ships with ultralytics

        old = pyyaml.safe_load((run / "args.yaml").read_text(encoding="utf-8")) if (run / "args.yaml").is_file() else {}
        m = re.search(r"yolo26([nsmlx])", str(old.get("model", "")))
        cfg = dict(model=spec.key, created="legacy", size=m[1] if m else spec.default_size,
                   imgsz=int(old.get("imgsz", spec.imgsz)), epochs=int(old.get("epochs", spec.default_epochs)),
                   hours=old.get("time"), weights=str(old.get("model", "")), smoke=run.name.endswith("smoke"),
                   data=str(a.data))
        cfg_file.parent.mkdir(parents=True, exist_ok=True)
        cfg_file.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    if cfg_file.is_file():  # an existing run: its stored settings win over the command line
        cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
        state = run_state(run)
        if state == "finished":
            print(f"[train] {run} already finished. Report: `thresholds --run {run.name}`; start a new run with "
                  "`train`.")
            return
        print(f"[train] {'resuming' if state == 'running' else 'restarting (no finished epoch yet)'} {run}")
        if Path(cfg["data"]) != a.data:
            print(f"[train] note: run was started with data {cfg['data']}; using {a.data} now")
    else:
        state = "new"
        size = a.size or spec.default_size
        cfg = dict(model=spec.key, created=time.strftime("%Y-%m-%d %H:%M:%S"), size=size,
                   imgsz=a.imgsz or spec.imgsz, epochs=a.epochs or spec.default_epochs, hours=a.hours,
                   weights=resolve_weights(a, size), smoke=a.smoke, data=str(a.data))
    cfg["data"] = str(a.data)
    size, imgsz = cfg["size"], int(cfg["imgsz"])

    yaml = write_dataset_yaml(spec, a.data, run, cfg["smoke"])
    batch = a.batch or auto_batch(spec, size, imgsz)
    cost = image_cost(size, imgsz)
    workers, val_workers = fit_workers(a.workers, a.val_workers, batch, cost)  # before importing torch (~1.4 GB)
    workers, val_workers = check_shm(workers), check_shm(val_workers)
    if not WINDOWS:
        print(f"[train] {workers} train + {val_workers} val data workers ({CPUS} CPUs)", flush=True)
    cfg.update(batch=batch, workers=workers)
    run.mkdir(parents=True, exist_ok=True)
    cfg_file.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    print(f"[train] run folder: {run}", flush=True)

    from ultralytics import YOLO

    trainer = make_trainer(val_workers)
    if state == "running":
        model = YOLO(str(run / "weights" / "last.pt"))
        add_memory_guard(model)
        model.train(resume=True, trainer=trainer, data=str(yaml), workers=workers, batch=batch, save_dir=str(run))
        return
    args = dict(spec.train_args, imgsz=imgsz, data=str(yaml), project=str(run.parent.resolve()), name=run.name,
                epochs=cfg["epochs"], batch=batch, workers=workers, exist_ok=True)
    if cfg.get("hours"):
        args["time"] = cfg["hours"]  # Ultralytics fits the epoch count (and LR schedule) to this many hours
    if cfg["smoke"]:
        args.update(epochs=1, fraction=0.03, plots=False, warmup_epochs=0.0, close_mosaic=0, time=None)
    model = YOLO(cfg["weights"])
    add_memory_guard(model)
    model.train(trainer=trainer, **args)


# ======================================================================================================================
# Stage 3: per-class thresholds + final report
# ======================================================================================================================
def thresholds(spec: ModelSpec, a: argparse.Namespace) -> None:
    if a.run:
        run = resolve_run(spec, a, a.run)
    else:
        done = [r for r in list_runs(spec, a, a.smoke) if (r / "weights" / "best.pt").is_file()]
        if not done:
            sys.exit(f"[thresholds] no run with weights/best.pt under {runs_root(spec, a)}; pass --run NAME_OR_PATH")
        run = done[-1]
    weights = run / "weights" / "best.pt"
    if not weights.exists():
        weights = run / "weights" / "last.pt"
    if not weights.exists():
        sys.exit(f"[thresholds] no weights in {run / 'weights'}; train first.")
    cfg = json.loads((run / "run_config.json").read_text()) if (run / "run_config.json").is_file() else {}
    imgsz = int(cfg.get("imgsz", spec.imgsz))
    size = cfg.get("size", spec.default_size)
    smoke = bool(cfg.get("smoke", a.smoke))
    print(f"[thresholds] run {run}")
    yaml = write_dataset_yaml(spec, a.data, run, smoke)
    if "torch" in sys.modules:  # `all`: give back the training run's cached GPU memory first
        import gc

        import torch

        gc.collect()
        torch.cuda.empty_cache()
    batch = a.batch or auto_batch(spec, size, imgsz)
    workers, _ = fit_workers(a.workers, 0, batch, image_cost(size, imgsz), inference=True)
    workers = check_shm(workers)

    from ultralytics import YOLO
    from ultralytics.utils.metrics import smooth

    names = data_class_names(spec, a.data)
    model = YOLO(str(weights))
    add_memory_guard(model)
    m = model.val(data=str(yaml), split="val", imgsz=imgsz, batch=batch, workers=workers, conf=0.001,
                  plots=True, project=str(run.resolve()), name="final_val", exist_ok=True)
    box, px = m.box, m.box.px
    rows, thr, tp_sum, fp_sum, nt_sum = [], {}, 0.0, 0.0, 0
    p_all, r_all, p_rel, r_rel = [], [], [], []
    for i, c in enumerate(box.ap_class_index):
        f1 = smooth(box.f1_curve[i], 0.05)
        # no correct detection at any confidence -> argmax would give 0.0 (accept everything); use the 0.25 default
        j = int(f1.argmax()) if f1.max() > 0 else int(np.searchsorted(px, 0.25))
        p, r, nt = float(box.p_curve[i, j]), float(box.r_curve[i, j]), int(m.nt_per_class[c])
        if r == 0:  # nothing correct at this threshold: count precision as 0, not Ultralytics' empty-curve 1.0
            p = 0.0
        tp = r * nt
        tp_sum, fp_sum, nt_sum = tp_sum + tp, fp_sum + tp / max(p, 1e-9) - tp, nt_sum + nt
        thr[names[c]] = round(float(px[j]), 3)
        p_all.append(p)
        r_all.append(r)
        if nt >= VAL_MIN_BOXES:
            p_rel.append(p)
            r_rel.append(r)
        flag = "" if nt >= VAL_MIN_BOXES else "few val boxes"
        flag += f" <{min(spec.targets):.0%}" if min(p, r) < min(spec.targets) else ""
        rows.append([f"{c:2d} {names[c]}", nt, f"{px[j]:.3f}", f"{p:.3f}", f"{r:.3f}",
                     f"{2 * p * r / max(p + r, 1e-9):.3f}", f"{box.all_ap[i, 0]:.3f}", flag.strip()])
    missing = [names[c] for c in range(len(names)) if c not in set(box.ap_class_index)]
    out = table(rows, ["class", "val_boxes", "conf_thr", "P", "R", "F1", "AP50", "note"])
    mp, mr = float(np.mean(p_all)), float(np.mean(r_all))
    rp = float(np.mean(p_rel)) if p_rel else float("nan")
    rr = float(np.mean(r_rel)) if r_rel else float("nan")
    micro_p, micro_r = tp_sum / max(tp_sum + fp_sum, 1e-9), tp_sum / max(nt_sum, 1)
    checks = "".join(
        f"Target {t:.0%}/{t:.0%}: macro {'MET' if min(mp, mr) >= t else 'NOT MET'}, "
        f"macro (classes with >= {VAL_MIN_BOXES} val boxes) {'MET' if min(rp, rr) >= t else 'NOT MET'}, "
        f"micro {'MET' if min(micro_p, micro_r) >= t else 'NOT MET'}\n" for t in spec.targets)
    summary = (
        f"{spec.title} | run {run.name} | weights {weights.name} | imgsz {imgsz}\n"
        "Ultralytics single threshold (mean over classes; a class with no detections counts as P=1): "
        f"P {box.mp:.3f}  R {box.mr:.3f}  mAP50 {box.map50:.3f}  mAP50-95 {box.map:.3f}\n"
        f"Per-class thresholds, macro over {len(p_all)} classes: P {mp:.3f}  R {mr:.3f}\n"
        f"Per-class thresholds, macro over {len(p_rel)} classes with >= {VAL_MIN_BOXES} val boxes: "
        f"P {rp:.3f}  R {rr:.3f}\n"
        f"Per-class thresholds, micro (box-weighted): P {micro_p:.3f}  R {micro_r:.3f}\n"
        + (f"No val boxes for: {', '.join(missing)}\n" if missing else "")
        + checks
        + "Note: thresholds are tuned and scored on the same val split, so these numbers are slightly optimistic.\n"
        + (spec.notes + "\n" if spec.notes else "")
    )
    (run / "thresholds.json").write_text(json.dumps({"model": spec.key, "weights": str(weights), "imgsz": imgsz,
                                                     "per_class_conf": thr}, indent=2))
    (run / "final_report.txt").write_text(summary + "\n" + out + "\n")
    print("\n" + out + "\n\n" + summary + f"Saved {run / 'thresholds.json'} and {run / 'final_report.txt'}")


# ======================================================================================================================
# Command line
# ======================================================================================================================
def main(spec: ModelSpec, doc: str) -> None:
    env = os.environ.get
    ap = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["prepare", "train", "thresholds", "all"],
                    help="all = prepare (skipped if --data is already prepared and --src is not set) + train + "
                         "thresholds")
    data_envs = "/".join(spec.data_env)
    ap.add_argument("--src", default=env("NHAI_SRC") or (r"C:\NHAI_Master_Dataset" if WINDOWS else None),
                    help="master dataset, read by prepare [env NHAI_SRC, default %(default)s]")
    ap.add_argument("--data", default=next((env(v) for v in spec.data_env if env(v)), None),
                    help=f"prepared {spec.title} dataset [env {data_envs}, default WORK/data]")
    ap.add_argument("--runs", default=env("NHAI_RUNS"),
                    help=f"root of all runs; this model's go to RUNS/model_{spec.key}/ [env NHAI_RUNS, default "
                         "WORK/runs]")
    default_work = spec.work_windows if WINDOWS else spec.work_linux
    ap.add_argument("--work", default=next((env(v) for v in spec.work_env if env(v)), None) or default_work,
                    help=f"base folder for the defaults above and downloaded weights [env {'/'.join(spec.work_env)}, "
                         "default %(default)s]")
    ap.add_argument("--run", default=None,
                    help="train: run folder name (under RUNS/model_x/) or path; created if missing, resumed if it "
                         "exists. thresholds: which run to report on (default: newest finished run)")
    ap.add_argument("--name", dest="run", help=argparse.SUPPRESS)  # older name of --run (Colab notebook)
    ap.add_argument("--resume", action="store_true", help="train: continue the newest unfinished run")
    ap.add_argument("--size", choices=list(SIZE_COST), default=None,
                    help=f"YOLO26 size for a new run (default {spec.default_size})")
    ap.add_argument("--imgsz", type=int, default=None, help=f"input size for a new run (default {spec.imgsz})")
    ap.add_argument("--weights", default=None,
                    help="start weights for a new run: .pt path or URL (default: Objects365-pretrained YOLO26 of "
                         "--size, downloaded to WORK/weights)")
    ap.add_argument("--epochs", type=int, default=None, help=f"default {spec.default_epochs}")
    ap.add_argument("--hours", type=float, default=None, help="optional time budget for a new run; overrides --epochs")
    ap.add_argument("--batch", type=int, default=0,
                    help="0 = from GPU memory; gradients accumulate to an effective batch of 64 either way")
    ap.add_argument("--workers", type=int, default=TRAIN_WORKERS,
                    help="train data workers (default %(default)s; on Windows lowered automatically if RAM is short)")
    ap.add_argument("--val-workers", type=int, default=VAL_WORKERS, help="default %(default)s")
    ap.add_argument("--smoke", action="store_true", help="1 epoch on 3%% of train, 300 val images, own *_smoke folder")
    ap.add_argument("--rebuild", action="store_true", help="prepare: rewrite images even if they exist")
    ap.add_argument("--merge", default=None,
                    help="prepare: merge classes, e.g. 'small_potholes=Potholes' (written into the prepared folder)")
    a = ap.parse_args()
    a.work = Path(a.work).expanduser().resolve()
    a.src = Path(a.src).expanduser().resolve() if a.src else None
    a.data = Path(a.data).expanduser().resolve() if a.data else a.work / "data"
    a.runs = Path(a.runs).expanduser().resolve() if a.runs else a.work / "runs"
    print(f"[paths] data={a.data}  runs={runs_root(spec, a)}" +
          (f"  src={a.src}" if a.stage in ("prepare", "all") else ""))
    src_given = bool(env("NHAI_SRC")) or any(x == "--src" or x.startswith("--src=") for x in sys.argv)
    skip_prepare = a.stage == "all" and (a.data / "train.txt").is_file() and not src_given
    if a.stage == "prepare" or (a.stage == "all" and not skip_prepare):
        prepare(spec, a.src, a.data, a.rebuild, a.merge)
    if a.stage in ("train", "all"):
        train(spec, a)
    if a.stage in ("thresholds", "all"):
        if a.stage == "all" and not a.run:  # report on the run this command just trained
            runs = list_runs(spec, a, a.smoke)
            a.run = str(runs[-1]) if runs else None
        thresholds(spec, a)
