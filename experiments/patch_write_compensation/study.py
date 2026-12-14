"""Separate recalculation of attention, MLP and both denominators from a finite difference."""

import argparse
from pathlib import Path

import numpy as np
import torch

from experiments.successive_patch_writes import study as old
from tf_sbir import patch_write_compensation as model
from tf_sbir.data import CLIP_MEAN, CLIP_STD, threaded_batches

BRANCH = "research/patch-write-compensation"
data, original, controls = old.data, old.original, old.controls
PREV = data.ROOT.parent / "successive-patch-writes"


def sources():
    return {**old.sources(), **old.prior.cross.common.sources(Path(__file__), Path(model.__file__))}


def extract(reader, paths, cache):
    mu = torch.tensor(CLIP_MEAN, device="cuda")[:,None,None]
    std = torch.tensor(CLIP_STD, device="cuda")[:,None,None]
    y = torch.empty((len(paths),len(model.PARTS),512),device="cuda")
    errors = torch.zeros(4,device="cuda")
    images = data.encode.Pixels(original.CACHE/"pixels", paths)
    start = 0
    for i, b in enumerate(threaded_batches(images, 64, 2, True)):
        x = b.cuda(non_blocking=True).permute(0,3,1,2).contiguous().float() / 255
        v = model.forward(reader, (x-mu)/std)
        sl = slice(start, start+len(b))
        target = cache[sl].cuda()
        diffs = ((v[:,:4].sum(1)-v[:,4]).abs().max(),
                 (v[:,5]-target[:,2,2]).abs().max(),
                 (v[:,6]+v[:,7]+v[:,8]-v[:,4]-v[:,5]).abs().max(),
                 (v[:,4]-(target[:,2,0]-target[:,0,0]-target[:,2,2]+target[:,0,2])).abs().max())
        errors = torch.maximum(errors,torch.stack(diffs))
        y[sl] = v.float()
        start += len(b)
        if i%96 == 0:
            print("rows",start,errors.tolist(),flush=True)
    assert start == len(paths) and errors.max()<1e-4 and torch.isfinite(y).all()
    return y, errors.tolist()


def covariance(v, ql, gl):
    # For each class, use all sketch-photo pairs (no role selection).
    # Center the class means across classes at equal class weight per modality.
    # Save only small matrices of cross-products, not the text profiles.
    n = len(ql)
    unique = ql.unique()
    q, g = [torch.stack([x[c == k].double().mean(0) for k in unique])
            for x,c in ((v[:n],ql),(v[n:],gl))]
    def center(x):
        return x - x.mean(0,keepdim=True)
    rows = []
    for a,b in ((q,g),(q,q),(g,g)):
        rows.append((center(a) @ center(b).transpose(1,2))/v.shape[-1])
    return torch.stack(rows,1).cpu().numpy()


@torch.inference_mode()
def run(split, commit):
    data.setup()
    base = old.PREVIOUS/f"trajectory-{split}.npz"
    file = PREV/f"writes-{split}.pt"
    prev = data.evaluate.read(PREV/"results"/f"writes-{split}.json")
    assert data.encode.sha(base)==prev["original"] and data.encode.sha(file)==prev["cache_sha256"]
    assert prev["sources"] == old.sources()
    q, g, ql, gl, paths, classes, coverage = data.evaluate.load_split(original.CACHE,split)
    assert classes==prev["classes"] and coverage==prev["coverage"]
    src = original.match(paths,ql,gl)
    keys = paths["sketch"] + paths["photo"]
    cache = torch.load(file, weights_only=True, mmap=True)
    assert cache["sources"]==old.sources() and cache["signature"]==data.encode.rows_digest(keys)
    reader = old.prior.cross.common.capture.reader()
    y, errors = extract(reader,keys,cache["grid"])
    words = data.word_banks()
    assert not any(p.requires_grad or p.grad is not None for p in reader.visual.parameters())
    arrays = {}
    with np.load(base) as a:
        for prompt in controls.PROMPTS:
            text = words[prompt].double()
            weights = 100 * (text - text.mean(0))
            v = (y.double() @ weights.T).float()
            arrays[prompt+"_class"] = covariance(v,ql.cuda(),gl.cuda())
            for tag in ("plain","local"):
                rows = torch.as_tensor(a[tag+"_query_index"],device="cuda")
                node = torch.as_tensor(a[tag+"_word"],device="cuda")
                val, count = controls.comparisons(v,len(ql),ql.cuda(),gl.cuda(),src,rows,node)
                arrays[tag+"_"+prompt] = val.cpu().numpy()
                arrays[tag+"_size"] = count.cpu().numpy()
                print(prompt,tag,"done",errors,flush=True)
            del v
    f = data.OUT/f"compensation-{split}.npz"
    np.savez_compressed(f,**arrays)
    data.encode.write_json(f.with_suffix(".json"),dict(
        split=split,device=torch.cuda.get_device_name(),classes=classes,coverage=coverage,seed=42,
        queries=len(ql),photos=len(gl),sources=sources(),branch=BRANCH,commit=commit,
        parts=model.PARTS,sites=controls.SITES,prompts=controls.PROMPTS,diagnostic=True,errors=errors,
        class_order=["cross","sketch","photo"],previous=prev["npz_sha256"],npz_sha256=data.encode.sha(f)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=data.SPLITS)
    p.add_argument("commit")
    args = p.parse_args()
    run(args.split,args.commit)
