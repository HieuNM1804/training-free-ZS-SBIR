import argparse
import hashlib
import json
import platform

import struct
FIELDS=('ap_all','p100','ap200','p200')
import sys
import time
import traceback
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from tf_sbir import data, metrics

ROOT = Path(__file__).resolve().parents[2]
INPUT = Path("/kaggle/input/datasets/b20dccn616nguynhutun/sketchy/Sketchy")
COVERAGE = {
    "sketch": (14179, "ca726b9f1c001f13af5c58035cf7b1ec996f15cae2b38f7007a4c892c5115576"),
    "photo": (17100, "a8bfe6933994e7b704d35af7386959246d271f5cc21db81676f0bb7d93548c2a"),
}
SEED = 42
RGB_BYTES = 224 * 224 * 3
U32 = struct.Struct("<I")
ATOL = 1e-6


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def save(path, obj):
    with path.open("x", encoding="utf8") as stream:
        json.dump(obj, stream, indent=2, allow_nan=False)


def ext1_paths(names, full):
    paths = {}
    for role, (count, expected) in COVERAGE.items():
        files, _ = data.collect_paths(INPUT, names, role)
        paths[role] = sorted(map(Path, files))
        rows = ["/kaggle/working/clip-rank/sketchy/input/" + p.relative_to(INPUT).as_posix()
                for p in paths[role]]
        if len(rows) != count or digest("\n".join(rows).encode()) != expected:
            raise ValueError(f"Ext-1 {role} coverage or order mismatch")
    queries = paths["sketch"]
    return paths["photo"], queries


def pixels(path):
    # Same uint8 HWC conversion as ext1_pair_replay.rgb_inference.pixels.
    with Image.open(path) as im:
        return np.array(im.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR),
                        dtype=np.uint8)


class Photos:
    def __init__(self, files):
        self.files = files

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        return torch.from_numpy(pixels(self.files[index]))


def index(worker, photos):
    worker.stdin.write(U32.pack(len(photos)))
    hasher = hashlib.sha256()
    for batch in data.threaded_batches(Photos(photos), 64, 8, False):
        raw = memoryview(batch.numpy()).cast("B")
        worker.stdin.write(raw)
        hasher.update(raw)
    worker.stdin.flush()
    ready = json.loads(worker.stdout.readline())
    modes = ready["modes"]
    if (not isinstance(modes, list) or not modes or not all(isinstance(m, str) for m in modes)
            or len(set(modes)) != len(modes)):
        raise ValueError("Invalid worker modes")
    return ready, hasher.hexdigest()


def send(worker, raw):
    worker.stdin.write(U32.pack(len(raw)))
    worker.stdin.write(raw)
    worker.stdin.flush()


def request(worker, path, shape):
    raw = pixels(path).tobytes()
    if len(raw) != RGB_BYTES:
        raise ValueError("Invalid sketch shape")
    started = time.perf_counter()
    send(worker, raw)
    size = 4 * shape[0] * shape[1]
    buf = worker.stdout.read(size)
    elapsed = time.perf_counter() - started
    if len(buf) != size:
        raise EOFError(f"Expected {size} score bytes, received {len(buf)}")
    scores = np.frombuffer(buf, dtype="<f4").reshape(shape)
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite worker scores")
    return torch.from_numpy(scores.copy()), elapsed


def ranked(row, k):
    # Same affine conversion and CPU topk as KD-SBIR / TorchMetrics.
    pred = ((row + 1.0) * 0.5).clamp(torch.finfo(row.dtype).eps, 1.0)
    return pred.topk(k, sorted=True).indices


def evaluate(scores,label,gallery):
    batch=[(r,label) for r in scores]
    return torch.cat([metrics.evaluate_batch(batch,gallery,k,p) for k,p in ((0,100),(200,200))],dim=1).numpy()
