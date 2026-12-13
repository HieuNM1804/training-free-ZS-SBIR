"""Independent one-pass pixel inference on original rows and canonical score replay."""

import argparse
from collections import defaultdict
from pathlib import Path
import time

import numpy as np
import torch
from PIL import Image

from experiments.layernorm_fiber import common, confirm, reflection
from tf_sbir import reflected_retrieval as api
from tf_sbir.data import CLIP_MEAN, CLIP_STD, threaded_batches


data = common.data
DEST = data.ROOT / "independent"


def sources():
    return {**reflection.sources(), **common.sources(Path(__file__), Path(api.__file__),
             data.ROOT / "tf_sbir/data.py", data.ROOT / "baselines/text601_k8_sum/native_clip.py")}


def verify_batch(model, paths, role, expected):
    with Image.open(common.capture.CACHE / "pixels" / paths[0]) as im:
        first = im.convert("RGB")
    with Image.open(common.capture.CACHE / "pixels" / paths[-1]) as im:
        last = im.convert("RGB")
    single = model.encode([first], role)
    repeated = model.encode([last, first, first], role)
    worst = max(float((batch[key][j] - expected[key][0].cuda()).abs().max())
                for key in expected for batch, j in ((single, 0), (repeated, 1), (repeated, 2)))
    assert worst < 5e-4, worst
    for k in repeated:
        torch.testing.assert_close(repeated[k][1], repeated[k][2], atol=1e-6, rtol=0)
    return worst


@torch.inference_mode()
def capture(worker):
    data.setup()
    start = time.monotonic()
    DEST.mkdir(exist_ok=True)
    ck = next(Path("/kaggle/input/datasets/nguynminhhiuu/clipvit32").rglob("ViT-B-32.pt"))
    model = api.ReflectedRetrieval(ck, data.base.REF / "anchors.pt")
    mean = torch.tensor(CLIP_MEAN, device="cuda")[:, None, None]
    sd = torch.tensor(CLIP_STD, device="cuda")[:, None, None]
    cache = common.capture.CACHE
    first = data.evaluate.read(cache / "seen/ready.json")["through_chunk"]
    end = data.evaluate.read(cache / "staged.json")["chunks"]
    count, tested = 0, {}
    signature = sources()
    for n in range(first + worker, end, 2):
        paths = data.evaluate.read(cache / f"chunk-{n:04}.json")
        dest = DEST / f"{n:04}.pt"
        sig = signature, data.encode.rows_digest(paths), api.BANK_SHA
        count += len(paths)
        if dest.exists():
            pack = torch.load(dest, mmap=True, weights_only=True)
            assert pack["signature"] == sig
            tested.update(pack["tests"])
            continue
        record = {}
        for role in ("sketch", "photo"):
            ids = [j for j, name in enumerate(paths) if name.split("/")[1] == role]
            if not ids:
                continue
            names = [paths[j] for j in ids]
            images = data.encode.Pixels(cache / "pixels", names)
            fields = defaultdict(list)
            for b in threaded_batches(images, 48, 2, True):
                x = b.cuda(non_blocking=True).permute(0, 3, 1, 2).contiguous().float() / 255.
                features = model.encode((x - mean) / sd, role)
                for k, v in features.items():
                    fields[k].append(v.cpu())
            output = {k: torch.cat(v) for k, v in fields.items()}
            assert all(torch.isfinite(x).all() and len(x) == len(ids) for x in output.values())
            tag = names[0].split("/")[0] + "/" + role
            if tag not in tested:
                tested[tag] = verify_batch(model, names, role, output)
            record[role] = ids, output
        tmp = dest.with_suffix(".partial")
        torch.save(dict(signature=sig, tests=tested, fields=record), tmp)
        tmp.replace(dest)
        if (n - first) % 20 < 2:
            print(n, count, tested, flush=True)
    assert all(not p.requires_grad and p.grad is None for p in model.reader.visual.parameters())
    data.encode.write_json(DEST / f"worker-{worker}.json", dict(rows=count, sources=signature,
           tests=tested, hardware=torch.cuda.get_device_name(), seconds=time.monotonic() - start))


def load(paths, through):
    ids = {p: j for role, rows in paths.items() for j, p in enumerate(rows)}
    assert len(ids) == sum(len(rows) for rows in paths.values())
    out = {role: {} for role in paths}
    seen = set()
    sig = sources()
    for n in range(through):
        names = data.evaluate.read(common.capture.CACHE / f"chunk-{n:04}.json")
        if not any(p in ids for p in names):
            continue
        pack = torch.load(DEST / f"{n:04}.pt", weights_only=True, mmap=True)
        assert pack["signature"] == (sig, data.encode.rows_digest(names), api.BANK_SHA)
        for role, (positions, tensors) in pack["fields"].items():
            pairs = [(j, names[pos]) for j, pos in enumerate(positions) if names[pos] in ids]
            if not pairs:
                continue
            src, rows = map(list, zip(*pairs))
            dst = [ids[p] for p in rows]
            assert seen.isdisjoint(rows) and all(paths[role][j] == p for j, p in zip(dst, rows, strict=True))
            seen.update(rows)
            for k, v in tensors.items():
                if k not in out[role]:
                    out[role][k] = torch.empty(len(paths[role]), v.shape[1])
                out[role][k][dst] = v[src]
    assert len(seen) == len(ids)
    return tuple({k: x.cuda() for k, x in out[role].items()} for role in ("sketch", "photo"))


@torch.inference_mode()
def replay(split):
    data.setup()
    cache = common.capture.CACHE
    rows = data.evaluate.read(cache / split / "rows.json")
    paths = {role: sorted(p for p in rows if p.split("/")[1] == role) for role in ("sketch", "photo")}
    through = data.evaluate.read(cache / split / "ready.json")["through_chunk"]
    q, g = load(paths, through)
    baseline = data.OUT / f"reflection-{split}.json"
    archived = data.evaluate.read(baseline)
    assert archived["sources"] == reflection.sources() and archived["bank"] == api.BANK_SHA
    for role, items in paths.items():
        original = ["/kaggle/working/clip-rank/" + p.split("/", 1)[0] + "/input/" + p.split("/", 1)[1] for p in items]
        assert data.encode.rows_digest(original) == archived["coverage"][role]["path_sha256"]
    labels = {role: torch.tensor([archived["classes"].index(p.split("/")[2]) for p in items])
              for role, items in paths.items()}
    ql, gl = labels["sketch"], labels["photo"]
    assert (len(ql), len(gl)) == confirm.COUNTS[split]
    metric = (200, 200) if split == "sketchy_2" else (0, 100)
    hist = []
    for i in range(0, len(ql), 64):
        sl = slice(i, i + 64)
        scores = api.ReflectedRetrieval.scores({k: v[sl] for k, v in q.items()}, g)
        hist.append(data.evaluate.evaluate_batch(list(zip(scores.cpu(), ql[sl], strict=True)), gl, *metric))
    result = torch.cat(hist).numpy()
    assert data.encode.sha(baseline.with_suffix(".npz")) == archived["npz_sha256"]
    with np.load(baseline.with_suffix(".npz")) as old:
        np.testing.assert_array_equal(old["query_index"], np.arange(len(ql)))
        diff = result.astype(float) - old[reflection.PRIMARY]
    report = dict(split=split, sources=sources(), queries=len(ql), gallery=len(gl), seed=42,
                  device=torch.cuda.get_device_name(), coverage=archived["coverage"], bank=api.BANK_SHA,
                  scores=(100 * result.mean(0, dtype=float)).tolist(), reference=data.encode.sha(baseline),
                  maximum_absolute_delta=np.abs(diff).max(0).tolist(),
                  mean_absolute_delta=np.abs(diff).mean(0).tolist(), delta_pp=(100 * diff.mean(0)).tolist())
    dest = DEST / f"replay-{split}.npz"
    np.savez_compressed(dest, scores=result, query_index=np.arange(len(ql)))
    report["npz_sha256"] = data.encode.sha(dest)
    data.encode.write_json(dest.with_suffix(".json"), report)
    print(split, report["scores"], report["delta_pp"], report["maximum_absolute_delta"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    action = p.add_mutually_exclusive_group(required=True)
    action.add_argument("--worker", type=int, choices=(0, 1))
    action.add_argument("--split", choices=tuple(confirm.COUNTS))
    args = p.parse_args()
    if args.split:
        replay(args.split)
    else:
        capture(args.worker)
