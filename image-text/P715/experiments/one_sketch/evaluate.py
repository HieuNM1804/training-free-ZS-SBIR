"""Inlined in the evaluator only. Called after the current score tensor is discarded."""
def persist_partial(out,stop,meta,ids,names,modes,labels,values,latency,path_data,flow,errors,adjacent):
    if stop%100 and stop!=len(ids):return
    start=((stop-1)//100)*100
    folder=out/'segments'
    folder.mkdir(exist_ok=True)
    stem=folder/f'{stop:05d}'
    if stem.with_suffix('.json').exists() or stem.with_suffix('.npz').exists():
        raise FileExistsError(str(stem))
    n,excluded,wins,ties=map(np.array,zip(*adjacent[start:stop]))
    joint,loss,tail=map(np.stack,zip(*flow[start:stop]))
    segment=dict(path_data=np.stack(path_data[start:stop]),joint=joint,loss=loss,tail=tail,
                 sketches=ids[start:stop],class_ids=labels[start:stop],latency_s=latency[start:stop],
                 pair_changes=np.array(errors[start:stop]),adj_n=n,adj_excluded=excluded,adj_wins=wins,adj_ties=ties,
                 **dict(zip(FIELDS,values[start:stop].transpose(2,0,1))))
    if not all(len(a)==stop-start for a in segment.values()):raise ValueError('incomplete segment')
    with stem.with_suffix('.tmp').open('xb') as f:np.savez_compressed(f,**segment)
    path=stem.with_suffix('.npz')
    stem.with_suffix('.tmp').rename(path)
    receipt=dict(status='partial_diagnostic',start=start,stop=stop,expected=len(ids),
                 query_sha=meta['query_ids_sha256'],gallery_sha=meta['gallery_rgb_sha256'],
                 lock_sha=digest((ROOT/'lock92.json').read_bytes()),sha=digest(path.read_bytes()),
                 classes=names,modes=modes,fields=FIELDS,pairs=PAIRS,pair_fields=PAIR_FIELDS,
                 run_sha=digest((out/'run.json').read_bytes()),audit_sha=digest((out/'audit.json').read_bytes()))
    save(stem.with_suffix('.writing'),receipt)
    stem.with_suffix('.writing').rename(stem.with_suffix('.json'))

"""Sketchy Ext-1 evaluator. Only raw RGB crosses the worker input pipe."""

import argparse
import hashlib
import json
import platform

import struct
from .diagnostics import ANCHORS, PAIRS, PAIR_FIELDS, FIELDS, MODES, analyze, make_counter, paired_ci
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


def measure(scores, label, gallery, counter):
    batch = [(row, label) for row in scores]
    primary = metrics.evaluate_batch(batch, gallery, 0, 100)
    diagnostic = metrics.evaluate_batch(batch, gallery, 200, 200)
    pred = ((scores + 1.) * .5).clamp(torch.finfo(scores.dtype).eps,1.)
    order = pred.topk(len(gallery),sorted=True).indices.numpy()
    top = pred.topk(200,sorted=True).indices.numpy()
    details, pairs, adj = analyze(pred.numpy(),order,top,gallery.numpy()==label,counter)
    np.testing.assert_allclose(details[:,3:].sum(1),primary[:,0].numpy(),atol=1e-6,rtol=0)
    from .diagnostics import ledger
    counts = ledger(pred.numpy(),order,top,gallery.numpy()==label)
    return np.column_stack((primary.numpy(),diagnostic[:,0].numpy(),details)), pairs, adj, counts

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


def summarize(values, labels, names, modes):
    rows = values.astype(np.float64)
    classes = np.array([rows[labels == i].mean(0) for i in range(len(names))])
    results = {}
    for i, mode in enumerate(modes):
        delta = rows[:, i, 0] - rows[:, ANCHORS[i], 0]
        class_delta = classes[:, i, 0] - classes[:, ANCHORS[i], 0]
        results[mode] = dict(
            means=dict(zip(FIELDS, rows[:, i].mean(0).tolist())),
            class_means=dict(zip(names, classes[:, i].tolist())),
            delta_ap_all_pp=100 * delta.mean().item(),
            sketches_up=int((delta > 0).sum()), sketches_down=int((delta < 0).sum()),
            classes_up=int((class_delta > 0).sum()), classes_down=int((class_delta < 0).sum()),
        )
    return results


@torch.inference_mode()
def run(out, full):
    started = time.perf_counter()
    torch.set_num_threads(1)
    names = sorted(data.UNSEEN_CLASSES["sketchy_1"])
    photos, paths = ext1_paths(names, full)
    shard=int(__import__('os').environ['CUDA_VISIBLE_DEVICES'])
    assert shard in [0,1] and len(paths)==14179
    audit_paths=paths
    paths=paths[shard::2]
    ids=[p.relative_to(INPUT).as_posix() for p in paths]
    gallery = torch.tensor([names.index(p.parent.name) for p in photos])
    sources = [Path(data.__file__), Path(metrics.__file__), *Path(__file__).parent.glob("*.py")]
    meta = dict(shard=shard,split="sketchy_1", seed=SEED, full=full, coverage=COVERAGE, queries=len(ids),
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

            from .path_pairs import measure as path_measure
            from .path_pairs import links
            from .path_pairs import RankAudit
            audit_pairs=RankAudit(gallery.numpy())
            source_ids=None
            path_data=[]
            errors, adjacent, flow = [], [], []
            for i, path in enumerate(paths):
                scores, latency[i] = request(worker, path, (len(modes), len(photos)))
                label = names.index(path.parent.name)
                labels[i] = label
                values[i], pairs, adj, counts = measure(scores,label,gallery,COUNTER)
                if source_ids is None:source_ids=links(photos,audit_paths)[shard::2]
                path_data.append(path_measure(scores.numpy(),(gallery==label).numpy(),source_ids[i]))
                flow.append(counts)
                errors.append(pairs)
                adjacent.append(adj)
                if i==0:
                    save(out/'first.json',{m:dict(score_sha256=digest(scores[k].numpy().tobytes()),rank_sha256=digest(ranked(scores[k],len(gallery)).numpy().tobytes())) for k,m in enumerate(modes)})
                assert scores.abs().max()<=1.000001, scores.abs().amax(1).tolist()
                kd=((scores + 1.) * .5).clamp(torch.finfo(scores.dtype).eps,1.)
                audit_pairs.add(scores.numpy(),kd.numpy(),kd.topk(len(gallery),sorted=True).indices.numpy(),label)
                del kd
                del scores
                persist_partial(out,i+1,meta,ids,names,modes,labels,values,latency,path_data,flow,errors,adjacent)
                if (i + 1) % 100 == 0:
                    print(i + 1, "/", len(paths), flush=True)
            worker.stdin.close()
            if worker.wait(timeout=60):
                raise RuntimeError("Worker failed on shutdown")
        finally:
            if worker.poll() is None:
                worker.kill()


    audit_pairs.save(out/"reciprocal.npz")
    meta["reciprocal_sha"]=digest((out/"reciprocal.npz").read_bytes())
    archive = out / "paired.npz"
    assert len(ids)==len(paths) and digest(chr(10).join(ids).encode())==meta["query_ids_sha256"]
    n, excluded, wins, ties = map(np.array,zip(*adjacent))
    joint,loss,tail = map(np.stack,zip(*flow))
    z = dict(path_data=np.stack(path_data),joint=joint,loss=loss,tail=tail,sketches=ids, class_ids=labels, classes=names, modes=modes,
             pairs=PAIRS,pair_fields=PAIR_FIELDS,latency_s=latency,pair_changes=np.array(errors),
             adj_n=n,adj_excluded=excluded,adj_wins=wins,adj_ties=ties,
             **dict(zip(FIELDS, values.transpose(2, 0, 1))))
    np.savez_compressed(archive, **z)
    # Paired intervals are computed on the union of both shards.
    meta.update(results=summarize(values, labels, names, modes),
                mean_worker_roundtrip_s=float(latency.mean()),
                seconds=time.perf_counter() - started, paired_sha256=digest(archive.read_bytes()),
                audit_sha256=digest((out / "audit.json").read_bytes()))
    save(out / "summary.json", meta)
    print(archive, meta["paired_sha256"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("outdir", type=Path)
    parser.add_argument("--full", action="store_true", required=True)
    args = parser.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    if any(args.outdir.iterdir()):
        parser.error("OUTDIR must be empty to preserve previous runs")
    try:
        run(args.outdir, args.full)
    except BaseException:
        save(args.outdir / "failure.json", {"traceback": traceback.format_exc()})
        raise
