import argparse
import hashlib
import json
import platform

import struct
from .diagnostics import ANCHORS, PAIRS, PAIR_FIELDS, FIELDS, MODES, analyze, make_counter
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
import os
SPLIT=os.environ['P117_SPLIT']
LOCK=json.loads((ROOT.parent/'lock.json').read_bytes())
INV=LOCK['inventory']['splits'][SPLIT]
INPUT=Path(INV['root'])
SEED = 42
RGB_BYTES = 224 * 224 * 3
U32 = struct.Struct("<I")
ATOL = 1e-6


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def save(path, obj):
    with path.open("x", encoding="utf8") as stream:
        json.dump(obj, stream, indent=2, allow_nan=False)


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


def measure(scores, label, gallery, counter):
    batch = [(row, label) for row in scores]
    primary = metrics.evaluate_batch(batch, gallery, 0, 100)
    diagnostic = metrics.evaluate_batch(batch, gallery, 200, 200)
    pred = ((scores + 1.) * .5).clamp(torch.finfo(scores.dtype).eps,1.)
    order = pred.topk(len(gallery),sorted=True).indices.numpy()
    top = pred.topk(200,sorted=True).indices.numpy()
    details, pairs, adj = analyze(pred.numpy(),order,top,gallery.numpy()==label,counter)
    np.testing.assert_allclose(details[:,3:].sum(1),primary[:,0].numpy(),atol=1e-6,rtol=0)
    return np.column_stack((primary.numpy(),diagnostic.numpy(),details[:,0])),pairs

FIELDS=('ap_all','p100','ap200','p200','hits200')
COUNTER = None

def evaluate(scores, label, gallery):
    global COUNTER
    if COUNTER is None:
        COUNTER = make_counter()
    return measure(scores,label,gallery,COUNTER)[0]

def audit(worker, paths, modes, gallery, names, out):
    shape = (len(modes), len(gallery))
    a = paths[0]
    b = next(p for p in paths if p.parent != a.parent)
    first, _ = request(worker, a, shape)
    request(worker, b, shape)
    last, _ = request(worker, a, shape)
    label = names.index(a.parent.name)
    before, after = (evaluate(x, label, gallery) for x in (first, last))
    checks = {}
    for i, mode in enumerate(modes):
        delta = float((first[i] - last[i]).abs().max())
        changed = {str(k): int((ranked(first[i], k) != ranked(last[i], k)).sum())
                   for k in (100, 200, len(gallery))}
        checks[mode] = dict(max_abs=delta, changed_positions=changed,
                            metric_delta=(after[i] - before[i]).tolist(),
                            passed=delta <= ATOL and not any(changed.values())
                            and np.array_equal(before[i], after[i]))
    # Only the deliberately malformed rejection probe carries two synthetic frames.
    send(worker, bytes(2 * RGB_BYTES))
    rejected = worker.stdout.read(7) == b"REJECT\n"
    report = dict(order=[p.relative_to(INPUT).as_posix() for p in (a, b, a)],
                  score_atol=ATOL, score_rtol=0, rank_atol=0, metric_atol=0,
                  fields=FIELDS, modes=checks, rejected_two=rejected,
                  invalid_bytes=2 * RGB_BYTES, rgb_bytes=RGB_BYTES,
                  isolation="synchronous pipes, worker seccomp, see denied in metadata",
                  restart_tested=False)
    save(out / "audit.json", report)
    if not rejected or not all(v["passed"] for v in checks.values()):
        raise RuntimeError("Worker failed isolation probe, see audit.json")



def run(out):
    started=time.perf_counter(); torch.set_num_threads(1)
    names=sorted(data.UNSEEN_CLASSES[SPLIT]);assert names==INV['classes']
    def files(role):
        z=[Path(k) for k in data.collect_paths(INPUT,names,role)[0]]
        assert [len(z),digest(chr(10).join(k.relative_to(INPUT).as_posix() for k in z).encode())]==INV[role]
        return z
    paths=files('sketch');photos=files('photo');audit_paths=paths;shard=0;full=True;COVERAGE=INV
    ids=[p.relative_to(INPUT).as_posix() for p in paths]
    gallery = torch.tensor([names.index(p.parent.name) for p in photos])
    sources = [Path(data.__file__), Path(metrics.__file__), *Path(__file__).parent.glob("*.py")]
    meta = dict(shard=shard,split=SPLIT, seed=SEED, full=full, coverage=COVERAGE, queries=len(ids),
                started_utc=datetime.now(timezone.utc).isoformat(), command=sys.argv,
                versions={p: version(p) for p in ("torch", "torchmetrics", "numba", "numpy", "Pillow")},
                python=platform.python_version(), platform=platform.platform(),
                query_ids_sha256=digest("\n".join(ids).encode()),
                code_sha256={p.resolve().relative_to(ROOT).as_posix(): digest(p.read_bytes())
                             for p in sources}, fields=FIELDS, metric_device="cpu",
                ties="KD-SBIR evaluate_batch, CPU TorchMetrics topk per cutoff")
    save(out / "run.json", meta)
    sys.path.insert(0,str(ROOT/'audit'))
    from launch import stage,launch as guarded,SHA
    lock=json.loads((ROOT/'lock92.json').read_bytes());dest=out.resolve()/'code'
    expected=stage(ROOT,dest,lock)
    blocked=[INPUT/'sketch',INPUT,(out/'run.json').resolve(),ROOT/'tf_sbir/data.py']
    launch=time.perf_counter()
    with (out/'worker.stderr').open('xb') as err, guarded(dest,out.resolve()/'tmp32',err,blocked) as (worker,proof):
        try:
            meta['startup_guard']=proof
            ready, rgb_hash = index(worker, photos)
            modes = ready["modes"]
            if tuple(modes)!=MODES or modes!=expected or ready['photos']!=len(photos) or ready['checkpoint']!=SHA: raise ValueError('mode/index mismatch')
            meta.update(worker=ready, gallery_rgb_sha256=rgb_hash,
                        startup_and_index_s=time.perf_counter() - launch,
                        change_reference="CLIP direct")
            audit(worker, audit_paths, modes, gallery, names, out)
            values = np.empty((len(paths), len(modes), len(FIELDS)), np.float32)
            labels = np.empty(len(paths), np.int32)
            latency = np.empty(len(paths))

            assert {'open','openat','socket','process_vm_readv'}<=set(ready['denied'])
            errors=[];counter=make_counter()
            for i,path in enumerate(paths):
                scores,latency[i]=request(worker,path,(len(modes),len(photos)))
                assert scores.abs().max()<=1.000001
                labels[i]=names.index(path.parent.name)
                values[i],pairs,_=measure(scores,int(labels[i]),gallery,counter)
                errors.append(pairs)
                if i%200==199:print(i+1,len(ids),flush=True)
            worker.stdin.close()
            if worker.wait(timeout=60):
                raise RuntimeError("Worker failed on shutdown")
        finally:
            if worker.poll() is None:
                worker.kill()


    archive = out / "paired.npz"
    assert len(ids)==len(paths) and digest(chr(10).join(ids).encode())==meta["query_ids_sha256"]
    assert set(labels)==set(range(len(names)))
    np.savez_compressed(archive,sketches=ids,class_ids=labels,classes=names,modes=modes,pairs=PAIRS,
         pair_fields=PAIR_FIELDS,latency_s=latency,pair_changes=np.array(errors),**dict(zip(FIELDS,values.transpose(2,0,1))))
    meta.update(paired_sha256=digest(archive.read_bytes()),seconds=time.perf_counter()-started)
    save(out/'summary.json',meta)

if __name__=='__main__':
    out=Path('full');out.mkdir();run(out)
