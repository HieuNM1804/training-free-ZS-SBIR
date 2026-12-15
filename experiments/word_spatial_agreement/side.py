"""Posterior-side ablation and exact source-pair perturbation bounds."""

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
from tf_sbir import spatial_condition_side as model, sketched_word_switch as switch
from tf_sbir import word_spatial_agreement as original_map
from tf_sbir.single_noun import geometry

original, data, ar = prev.original, prev.data, prev.ar
local_agreement_retrieval = prev.local_agreement_retrieval
BRANCH = "research/word-spatial-agreement"
KEYS = model.KEYS
PLAN = ("Pilot mechanism check after joint vs conditional. Hold the 3D probe, both "
        "word laws and all likelihoods fixed. Change which word draw determines the "
        "observed spatial bit. H1: on paired source rows the photo prior has lower "
        "mean Gini impurity and smaller total variation and absolute W change than "
        "the sketch prior. H2: conditioning the sketch yields more within-class wins "
        "than conditioning the photo and beats shuffled and opposite. Require both "
        "splits. Compare to the joint score, including AP, misses and source hits. "
        "No parameter tuning, transfer or selection from these diagnostic arms.")


def sources():
    return {**pilot.sources(), **original.common.sources(Path(__file__), Path(model.__file__))}


@torch.inference_mode()
def run(split, commit):
    data.setup()
    _, _, ql, gl, paths, classes, coverage = data.evaluate.load_split(data.base.CACHE, split)
    ids = original.probe.pilot(paths["sketch"])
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
                info.update(original_map.projected(*saved[0][:3], words["target"]))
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
    support = torch.ones(3, device="cuda")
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
            coords = q["detail"][sl]@block["basis"]
            likelihood = original_map.agreement(coords@block["profile"])
            z, err, minima = model.scores(q["lexical"][sl], block["lexical"], geom[:, ix], likelihood, wrong)
            error, support = torch.maximum(error, err), torch.minimum(support, minima)
            for k, v in z.items():
                panels[k].append(v)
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
    assert error.max()<2e-6 and support.min()>0, (error, support)
    chosen = source.cuda()
    x, y = q["lexical"], g["lexical"][chosen]
    coords = (q["detail"][:, None, :]@g["basis"][chosen])
    probability = original_map.agreement((coords@g["profile"][chosen])[:, 0])/2
    radius = coords[:, 0].norm(dim=1)
    arrays["posterior"] = torch.stack([model.measure(a, b, probability, radius)
                                       for a, b in ((y, x), (x, y))], 1).cpu().numpy()
    arrays["radius"] = radius.cpu().numpy()
    f = data.OUT/f"side-pilot-{split}.npz"
    np.savez_compressed(f, **arrays)
    data.encode.write_json(f.with_suffix(".json"), dict(
        split=split, classes=classes, queries=len(ql), photos=len(gl), coverage=coverage,
        device=torch.cuda.get_device_name(), seed=42, anchors=len(refs), bank=digest, commit=commit,
        branch=BRANCH, sources=sources(), plan=PLAN, results=results, keys=KEYS,
        support=support.tolist(), errors=error.tolist(),
        phase="pilot", fields=model.FIELDS, arms=model.ARMS, panel=len(ids), columns=("AP", "P", *original.pilot.origin.SINGLES),
        npz_sha256=data.encode.sha(f)))


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=("sketchy_1", "sketchy_2"))
    p.add_argument("commit")
    args = p.parse_args()
    run(args.split, args.commit)
