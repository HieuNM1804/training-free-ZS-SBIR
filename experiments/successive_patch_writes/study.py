"""Split the observed patch message into spatial selection and uniform transmission at blocks 11/12."""

import argparse
from pathlib import Path

import numpy as np
import torch

from experiments.paired_domain_geometry import study as original
from experiments.word_role_trajectory import controls, study as prior
from tf_sbir import successive_patch_writes as model
from tf_sbir.data import CLIP_MEAN, CLIP_STD, threaded_batches

data = prior.data
BRANCH = "research/successive-patch-writes"
PREVIOUS = data.ROOT.parent / "word-role-trajectory/results"
PLAN = ("Check if suppressing penultimate or final patch transmission or only spatial selection "
        "changes photo minus sketch role separation among different instances of a class. "
        "Compare both fixed prompts. Include the factorial interaction, initially no retrieval intervention.")


def sources():
    return {**controls.sources(), **prior.cross.common.sources(Path(__file__), Path(model.__file__))}


def extract(reader, paths, u):
    mu = torch.tensor(CLIP_MEAN, device="cuda")[:, None, None]
    sd = torch.tensor(CLIP_STD, device="cuda")[:, None, None]
    images = data.encode.Pixels(original.CACHE/"pixels", paths)
    y = torch.empty(len(u), 3, 3, u.size(1), device="cuda")
    worst, start = 0., 0
    for i, b in enumerate(threaded_batches(images, 64, 2, True)):
        x = b.cuda(non_blocking=True).permute(0,3,1,2).contiguous().float() / 255
        block, error = model.forward(reader, (x-mu)/sd)
        sl = slice(start, start+len(b))
        y[sl] = block.permute(2,0,1,3)
        worst = max(worst, float(error), float((block[-1,-1] - u[sl]).abs().max()))
        assert worst < 1e-4, worst
        start += len(b)
        if i % 64 == 0:
            print(start, worst, flush=True)
    assert start == len(u) and torch.isfinite(y).all()
    return y, worst


@torch.inference_mode()
def run(split, commit):
    data.setup()
    file = PREVIOUS/f"trajectory-{split}.npz"
    info = data.evaluate.read(file.with_suffix(".json"))
    assert data.encode.sha(file) == info["npz_sha256"] and info["sources"] == prior.sources()
    q, g, ql, gl, paths, classes, coverage = data.evaluate.load_split(original.CACHE, split)
    assert classes == info["classes"] and coverage == info["coverage"]
    src = original.match(paths, ql, gl)
    reader = prior.cross.common.capture.reader()
    rows = paths["sketch"]+paths["photo"]
    y, peak = extract(reader, rows, torch.cat((q["native"], g["native"])))
    assert not any(p.requires_grad or p.grad is not None for p in reader.visual.parameters())
    cache = data.ROOT/f"writes-{split}.pt"
    torch.save(dict(grid=y.cpu(), signature=data.encode.rows_digest(rows), sources=sources()), cache)
    words = data.word_banks()
    arrays = {}
    with np.load(file) as a:
        for prompt in controls.PROMPTS:
            text = words[prompt].double()
            keys = np.unique(np.concatenate([a[tag+"_word"] for tag in ("plain","local")]))
            weights = 100 * (text[keys] - text.mean(0))
            v = (y.reshape(len(y), 9, -1).double() @ weights.T).float()
            for tag in ("plain", "local"):
                ids = torch.as_tensor(a[tag+"_query_index"],device="cuda")
                node = torch.as_tensor(np.searchsorted(keys, a[tag+"_word"]),device="cuda")
                val, count = controls.comparisons(v, len(ql), ql.cuda(), gl.cuda(), src, ids, node)
                arrays[tag+"_"+prompt] = val.cpu().numpy().reshape(len(ids), 6, 3, 3)
                arrays[tag+"_size"] = count.cpu().numpy()
                print(prompt, tag, "done", peak, flush=True)
    path = data.OUT/f"writes-{split}.npz"
    np.savez_compressed(path, **arrays)
    data.encode.write_json(path.with_suffix(".json"), dict(split=split, device=torch.cuda.get_device_name(),
        classes=classes, coverage=coverage, seed=42, queries=len(ql), photos=len(gl),
        sources=sources(), branch=BRANCH, commit=commit, diagnostic=True, words=601, peak=peak,
        original=info["npz_sha256"], modes=model.MODES, sites=controls.SITES, prompts=controls.PROMPTS,
        plan=PLAN, cache_sha256=data.encode.sha(cache), npz_sha256=data.encode.sha(path)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=data.SPLITS)
    p.add_argument("commit")
    args = p.parse_args()
    run(args.split, args.commit)
