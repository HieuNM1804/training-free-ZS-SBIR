"""Locked-arm follow-up. Pipeline the unchanged evaluator with independent GPU scoring."""

import argparse
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from experiments.conditional_photo_offset import study as prev
from experiments.word_spatial_agreement import condition as pilot
from tf_sbir import conditional_word_spatial as model, sketched_word_switch as switch
from tf_sbir.single_noun import geometry

original, data, ar = prev.original, prev.data, prev.ar
local_agreement_retrieval = prev.local_agreement_retrieval
BRANCH = "research/word-spatial-agreement"
KEYS = tuple("locked_"+v for v in model.VARIANTS)
PLAN = ("Post-pilot full Sketchy. Same conditional candidate, same controls on locked G. "
        "No other candidate or native arm promoted. For independent pixel replay require "
        "AP above 75 on both full splits, equal-split AP mean above WG, joint, full-map "
        "control and previous conditional-name candidate, both full source wins higher "
        "than WG, opposite and shuffled, total source hits higher than WG. On sources "
        "absent from pilot require higher equal-split AP and wins than WG. Report "
        "the two-order attribution, strong B1 and number of misses. No TU before a "
        "separate pixel replay and lock.")


def sources():
    return {**pilot.sources(), **original.common.sources(Path(__file__), Path(model.__file__))}


@torch.inference_mode()
def run(split, commit):
    data.setup()
    _, _, ql, gl, paths, classes, coverage = data.evaluate.load_split(data.base.CACHE, split)
    ids = np.arange(len(ql))
    source = original.pilot.origin.previous.original.match(paths, ql, gl)[ids]
    raw, digest = original.common.capture.reference()
    bank = original.pilot.reference.bank
    rows = data.evaluate.read(original.pilot.reference.CACHE / "seen/rows.json")
    assert data.encode.rows_digest(rows) == bank.SEEN
    refs = [r for r in rows if r.split("/")[1] == "photo"]
    assert len(refs) == 4096 and [bank.row_id(p) for p in refs] == raw["ids"]
    checkpoint = next(Path("/kaggle/input/datasets/nguynminhhiuu/clipvit32").rglob("ViT-B-32.pt"))
    encoder = local_agreement_retrieval.LocalAgreementRetrieval(checkpoint, data.base.REF/"anchors.pt")
    filters = original.model.filters(encoder.reader)

    anchors = prev.extract(encoder, filters, refs, "photo")
    mu, white, _ = geometry(anchors["visual"].cpu())
    words = data.word_banks()
    photos, queries = defaultdict(list), defaultdict(list)
    decompose = switch.evidence.decompose

    def encode(rows, role, out):
        # A scoped observer of the return value in a single-threaded encoder.
        # No change to the model or the returned native features.
        for i, pixels in enumerate(ar.earlier.batches(rows)):
            saved, static = [], []
            def tapped(reader, x):
                y = decompose(reader, x)
                saved.append(y)
                return y
            def observe(module, inputs, y):
                static.append(original.model.read(encoder.reader, y[1:], filters))
            hook = encoder.reader.blocks[-2].register_forward_hook(observe)
            try:
                with patch.object(switch.evidence, "decompose", tapped):
                    info = encoder.encode(pixels, role)
            finally:
                hook.remove()
            assert len(saved)==len(static)==1
            info["visual"] = F.normalize((static[0]-mu)@white, dim=-1)
            if role=="photo":
                info.update(model.projected(*saved[0][:3], words["target"], keep_full=True))
            else:
                info["detail"] = switch.detail(pixels)/7
            for k, x in info.items():
                out[k].append(x)
            if i%96==0:
                print(role, i, flush=True)
        return {k: torch.cat(v) for k, v in out.items()}

    g = encode(paths["photo"], "photo", photos)
    photos.clear()
    q = encode([paths["sketch"][i] for i in ids], "sketch", queries)
    queries.clear()
    assert not any(p.requires_grad or p.grad is not None for p in encoder.reader.visual.parameters())
    wrong = torch.randperm(601, generator=torch.Generator().manual_seed(42)).cuda()
    hist, results = defaultdict(list), {}
    error = torch.zeros(3, device="cuda")
    support = torch.tensor([1., 0.], device="cuda")
    pool = ThreadPoolExecutor(max_workers=2)
    pending = deque()

    @torch.inference_mode()
    def measure(score, labels, diag, canonical):
        ap = data.metric(score, labels, gl, split, canonical=canonical)
        return torch.cat((ap, diag), 1)

    def collect():
        key, future = pending.popleft()
        hist[key].append(future.result())

    for i in range(0, len(ids), 32):
        sl = slice(i, i+32)
        kl = prev.reflected_retrieval.gaussian.divergence(q["inverse"][sl], q["logdet"][sl],
                                                         g["covariance"], g["logdet"])
        geom = ((q["point"][sl]@g["point"].T+q["visual"][sl]@g["visual"].T)/2)*(-kl).exp()
        panels = defaultdict(list)
        for j in range(0, len(gl), 512):
            ix = slice(j, j+512)
            block = {key: v[ix] for key, v in g.items()}
            spatial = model.spatial(q["detail"][sl], block)
            z, mass = model.scores(q["lexical"][sl], block["lexical"], geom[:, ix], spatial, wrong)
            other = (1-mass)*z["opposite"]
            error = torch.maximum(error, torch.stack((
                (mass*z["conditional"]+other-z["own"]).abs().max(),
                (mass*z["conditional"]-.5*z["joint"]).abs().max(),
                (mass*z["own"]-.5*z["shared"]).abs().max())))
            support = torch.stack((torch.minimum(support[0], mass.min()), torch.maximum(support[1], mass.max())))
            for k, v in z.items():
                panels["locked_"+k].append(v)
        labels = ql[ids[sl]]
        for key in KEYS:
            score = torch.cat(panels[key], 1)
            assert torch.isfinite(score).all()
            diag = original.pilot.origin.rows(score, source[sl], labels.cuda(), gl.cuda()).cpu()
            pending.append((key, pool.submit(measure, score.cpu(), labels, diag, i%4096==0)))
            if len(pending)>=24:
                collect()
        if i%256==0:
            print("queries", i, flush=True)
    while pending:
        collect()
    pool.shutdown()
    arrays = dict(query_index=ids, class_id=ql[ids].numpy(), source_id=source.cpu().numpy())
    for key in KEYS:
        z = arrays[key] = torch.cat(hist[key]).numpy()
        results[key] = dict(**original.summarize(z), win=float(z[:, 5].mean(dtype=float)))
        print(key, results[key], flush=True)
    assert error.max()<2e-6 and support[0]>0 and support[1]<1, (error, support)
    f = data.OUT/f"condition-full-{split}.npz"
    np.savez_compressed(f, **arrays)
    data.encode.write_json(f.with_suffix(".json"), dict(
        split=split, classes=classes, queries=len(ql), photos=len(gl), coverage=coverage,
        device=torch.cuda.get_device_name(), seed=42, anchors=len(refs), bank=digest, commit=commit,
        branch=BRANCH, sources=sources(), plan=PLAN, results=results, keys=KEYS,
        support=support.tolist(), errors=error.tolist(),
        phase="full", panel=len(ids), columns=("AP", "P", *original.pilot.origin.SINGLES),
        npz_sha256=data.encode.sha(f)))


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=("sketchy_1", "sketchy_2"))
    p.add_argument("commit")
    args = p.parse_args()
    run(args.split, args.commit)
