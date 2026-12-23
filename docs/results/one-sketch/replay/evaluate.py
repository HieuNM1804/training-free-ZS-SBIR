"""Sketchy Ext-1 evaluator. Only raw RGB crosses the worker input pipe."""

import argparse
import hashlib
import json
import platform
import random
import struct
import subprocess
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
FIELDS = ("ap_all", "p100", "ap200", "hits200", "entered200", "left200")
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
    if not full:
        rng = random.Random(SEED)
        groups = {name: [] for name in names}
        for p in queries:
            groups[p.parent.name].append(p)
        old = {p for name in names for p in rng.sample(groups[name], 6)}
        queries = [p for name in names for p in rng.sample([x for x in groups[name] if x not in old], 20)]
        assert len(old)==150 and len(queries)==500 and not set(queries).intersection(old)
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


def evaluate(scores, label, gallery):
    batch = [(row, label) for row in scores]
    primary = metrics.evaluate_batch(batch, gallery, 0, 100)
    diagnostic = metrics.evaluate_batch(batch, gallery, 200, 200)
    hits = []
    for row in scores:
        ids = ranked(row, 200)
        hits.append(set(ids[gallery[ids] == label].tolist()))
    changes = [[len(h), len(h - hits[1]), len(hits[1] - h)] for h in hits]
    return torch.cat((primary, diagnostic[:, :1], torch.tensor(changes)), 1).numpy()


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
        delta = rows[:, i, 0] - rows[:, 1, 0]
        class_delta = classes[:, i, 0] - classes[:, 1, 0]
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
    if full: raise ValueError("development only")
    paths=paths[:1]+paths[:0:-1]
    ids = [p.relative_to(INPUT).as_posix() for p in paths]
    gallery = torch.tensor([names.index(p.parent.name) for p in photos])
    sources = [Path(data.__file__), Path(metrics.__file__), *Path(__file__).parent.glob("*.py")]
    meta = dict(split="sketchy_1", seed=SEED, full=full, coverage=COVERAGE, queries=len(ids),
                started_utc=datetime.now(timezone.utc).isoformat(), command=sys.argv,
                versions={p: version(p) for p in ("torch", "torchmetrics", "numpy", "Pillow")},
                python=platform.python_version(), platform=platform.platform(),
                query_ids_sha256=digest("\n".join(ids).encode()),
                code_sha256={p.resolve().relative_to(ROOT).as_posix(): digest(p.read_bytes())
                             for p in sources}, fields=FIELDS, metric_device="cpu",
                ties="KD-SBIR evaluate_batch, CPU TorchMetrics topk per cutoff")
    save(out / "run.json", meta)
    cmd = [sys.executable, "-u", "-m", "experiments.one_sketch.worker"]
    launch = time.perf_counter()
    with (out / "worker.stderr").open("xb") as err, subprocess.Popen(
        cmd, cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err,
        close_fds=True, env={k:v for k,v in __import__("os").environ.items() if k in ("PATH","LD_LIBRARY_PATH","CUDA_VISIBLE_DEVICES","LANG","VIRTUAL_ENV")},
    ) as worker:
        try:
            ready, rgb_hash = index(worker, photos)
            modes = ready["modes"]
            meta.update(worker=ready, gallery_rgb_sha256=rgb_hash,
                        startup_and_index_s=time.perf_counter() - launch,
                        change_reference=modes[1])
            audit(worker, paths, modes, gallery, names, out)
            values = np.empty((len(paths), len(modes), len(FIELDS)), np.float32)
            labels = np.empty(len(paths), np.int32)
            latency = np.empty(len(paths))
            changed=[]
            for i, path in enumerate(paths):
                scores, latency[i] = request(worker, path, (len(modes), len(photos)))
                label = names.index(path.parent.name)
                labels[i] = label
                values[i] = evaluate(scores, label, gallery)
                def good(mode):
                    ids=ranked(scores[modes.index(mode)],200)
                    return set(ids[gallery[ids]==label].tolist())
                old,query,sym,h=map(good,['Z','query','sym','layout'])
                lost=old-query
                def ranks(mode):
                    order=ranked(scores[modes.index(mode)],len(gallery)).numpy()
                    return np.argsort(order)+1
                good_mask=(gallery==label).numpy()
                first,second,null=map(ranks,['sym','layout','null'])
                def segments(r,mode):
                    loc=np.sort(r[good_mask]); ap=np.arange(1,len(loc)+1)/loc/len(loc)
                    assert abs(ap.sum()-values[i,modes.index(mode),0])<2e-6
                    return [float(ap[loc<=200].sum()),float(ap[loc>200].sum())]
                fp=(first<=200)&~good_mask
                row=[len(h-sym),len(sym-h),int(fp.sum()),int((fp&(null<=200)).sum()),int(((second>200)&fp&(null<=200)).sum())]
                for ranks_ in (first,second):
                    row.append(int((ranks_[~good_mask][None,:]<ranks_[good_mask][:,None]).sum()))
                wrong=first[~good_mask][None,:]<first[good_mask][:,None]
                new=second[~good_mask][None,:]<second[good_mask][:,None]
                changed.append(row+[int((wrong&~new).sum()),int((new&~wrong).sum())]+segments(first,'sym')+segments(second,'layout'))
                f,g,k=[set(ranked(scores[modes.index(m)],200).tolist()) for m in ('sym','layout','null')]
                fp={z for z in f if not good_mask[z]}
                overlap=fp&k
                others=fp-k
                changed[-1]+=[len(overlap),len(overlap-g),len(others),len(others-g)]
                if i in [0,1,len(paths)-1]:
                    save(out/f'scores_{i}.json',{m:dict(score_sha256=digest(scores[j].numpy().tobytes()),rank_sha256=digest(ranked(scores[j],len(gallery)).numpy().tobytes())) for j,m in enumerate(modes)})
                del scores
                if (i + 1) % 100 == 0:
                    print(i + 1, "/", len(paths), flush=True)
            worker.stdin.close()
            if worker.wait(timeout=60):
                raise RuntimeError("Worker failed on shutdown")
        finally:
            if worker.poll() is None:
                worker.kill()
    save(out / "entered_left.json", changed)
    archive = out / "paired.npz"
    np.savez_compressed(archive, sketches=ids, class_ids=labels, classes=names, modes=modes,
                        latency_s=latency, **dict(zip(FIELDS, values.transpose(2, 0, 1))))
    meta.update(results=summarize(values, labels, names, modes),
                mean_worker_roundtrip_s=float(latency.mean()),
                seconds=time.perf_counter() - started, paired_sha256=digest(archive.read_bytes()),
                audit_sha256=digest((out / "audit.json").read_bytes()))
    save(out / "summary.json", meta)
    print(archive, meta["paired_sha256"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("outdir", type=Path)
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    if any(args.outdir.iterdir()):
        parser.error("OUTDIR must be empty to preserve previous runs")
    try:
        run(args.outdir, args.full)
    except BaseException:
        save(args.outdir / "failure.json", {"traceback": traceback.format_exc()})
        raise
