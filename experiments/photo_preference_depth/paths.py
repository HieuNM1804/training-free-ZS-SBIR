"""Route the last photo patch write through the skip and MLP on the frozen WG ranker."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.conditional_photo_offset import study as prev
from tf_sbir import photo_preference_paths as model, photo_preference_depth as depth
from tf_sbir.single_noun import geometry

original, data, ar = prev.original, prev.data, prev.ar
local_agreement_retrieval = prev.local_agreement_retrieval
BRANCH = "research/photo-preference-depth"
PLAN = ("Diagnostic after depth study. Hold sketch and G fixed. Route each photo's "
        "last patch message separately through the skip and MLP. At each edge separate "
        "word assignment from the sorted spectrum of probabilities. H1: more than half "
        "the decrease of native and reflected A in a fixed WG head vs all class photos "
        "comes from the skip path. H2: restoring the message improves official AP but "
        "reduces within-class source wins. The order term provides over half the AP "
        "gain and the mass term over half the within-class loss. H3: restoring the message "
        "raises agreement with W and lowers agreement with G across different sources. "
        "Check on both full splits, use mean over both orders of each two-way swap. No "
        "variant selection or TU.")


def sources():
    return {**prev.sources(), **original.common.sources(Path(__file__), Path(model.__file__), Path(depth.__file__))}


def traced(encoder, pixels, filters):
    mid, out = [], []
    block, v = encoder.reader.blocks[-1], encoder.reader.visual
    static = []
    hooks = [encoder.reader.blocks[-2].register_forward_hook(
                 lambda l, x, y:static.append(original.model.read(encoder.reader, y[1:], filters))),
             block.ln_2.register_forward_pre_hook(lambda l, x:mid.append(x[0])),
             v.ln_post.register_forward_pre_hook(lambda l, x:out.append(x[0]))]
    try:
        info = encoder.encode(pixels, "photo")
    finally:
        for hook in hooks:
            hook.remove()
    assert len(mid)==4 and len(out)==7
    read = lambda h: v.ln_post(h)@v.proj
    assert (out[0]-mid[0]-encoder.fiber.mlp(mid[0])).abs().max()<1e-4
    for key, j, k in (("native", 1, 1), ("reflected", 3, 6)):
        assert (out[k]-mid[j]-encoder.fiber.mlp(mid[j])).abs().max()<1e-4
        logits = model.readouts(mid[0], mid[j], out[0], out[k], read, encoder.nouns.photo)
        info[key] = logits.softmax(-1)
    info["visual"], = static
    return info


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

    group = defaultdict(list)
    for i, pixels in enumerate(ar.earlier.batches(paths["photo"])):
        for key, val in traced(encoder, pixels, filters).items():
            group[key].append(val)
        if i%96==0:
            print("photo", i, flush=True)
    g = {k: torch.cat(v) for k, v in group.items()}
    del group
    q = prev.extract(encoder, filters, paths["sketch"], "sketch")
    for x in (g, q):
        x["visual"] = F.normalize((x["visual"]-mu)@white, dim=-1)
    assert not any(p.requires_grad or p.grad is not None for p in encoder.reader.visual.parameters())
    error = (g["reflected"][:, -1]-g["lexical"]).abs().max().item()
    assert error<1e-4, error
    g["reflected"][:, -1] = g["lexical"]
    affinity = torch.stack([g[key].double().sqrt().sum(2)/601**.5 for key in ("native", "reflected")])
    probs = {k: x.contiguous() for k, x in model.distributions(g["reflected"]).items()}
    for key, post in probs.items():
        assert torch.equal(post.sort(1).values, probs[key[-2:]].sort(1).values)
        assert (post.sum(1)-1).abs().max()<1e-5
    pieces, hist = defaultdict(lambda:defaultdict(list)), defaultdict(list)
    for i in range(0, len(ids), 64):
        sl = slice(i, i+64)
        x = {k: v[sl] for k, v in q.items()}
        kl = prev.reflected_retrieval.gaussian.divergence(x["inverse"], x["logdet"],
                                                         g["covariance"], g["logdet"])
        geom = ((x["point"]@g["point"].T+x["visual"]@g["visual"].T)/2)*(-kl).exp()
        point = x["lexical"]
        all_scores = {key: (point@p.T)*geom for key, p in probs.items()}
        assert torch.equal(all_scores["11"], encoder.scores(x, g))
        labels = ql[sl]
        for key, score in all_scores.items():
            assert torch.isfinite(score).all()
            ap = data.metric(score, labels, gl, split, canonical=i%4096==0)
            diag = original.pilot.origin.rows(score, source[sl], labels.cuda(), gl.cuda()).cpu()
            hist[key].append(torch.cat((ap, diag), 1))
        all_scores.update(G=geom, W=point@g["lexical"].T)
        for c in labels.unique().tolist():
            r, t = torch.where(labels==c)[0].cuda(), torch.where(gl==c)[0].cuda()
            for key, score in all_scores.items():
                pieces[c][key].append(score[r[:, None], t[None]])
        if i%1024==0:
            print("scored", i, flush=True)
    k = 10
    out = defaultdict(list)
    for c in range(len(classes)):
        src = source[torch.where(ql==c)[0]].cpu()
        assert (gl[src]==c).all()
        local = (gl==c).long().cumsum(0)[src]-1
        tables = {key: torch.cat(v) for key, v in pieces[c].items()}
        a = affinity[:, gl==c]
        metrics, expo, count = model.preference(tables, local.cuda(), a[1], tables["G"], tables["W"], k)
        selected = depth.weights(tables["11"], k).mean(0)/k-1/a.shape[1]
        out["native"].append((selected@a[0]).cpu())
        out["reflected"].append(expo.cpu())
        out["pairs"].append(count.cpu())
        out["metrics"].append(metrics.cpu())
        out["average"].append(a.mean(1).cpu())
    arrays = dict(query_index=ids, class_id=ql.numpy(), source_id=source.cpu().numpy(),
                  **{k: torch.stack(v).numpy() for k, v in out.items()})
    results = {}
    for key in model.KEYS:
        z = arrays[key] = torch.cat(hist[key]).numpy()
        results[key] = dict(**original.summarize(z), win=float(z[:, 5].mean(dtype=float)))
        print(key, results[key], flush=True)
    f = data.OUT/f"paths-{split}.npz"
    np.savez_compressed(f, **arrays)
    data.encode.write_json(f.with_suffix(".json"), dict(
        split=split, classes=classes, queries=len(ql), photos=len(gl), coverage=coverage,
        device=torch.cuda.get_device_name(), seed=42, anchors=len(refs), bank=digest, commit=commit,
        branch=BRANCH, sources=sources(), plan=PLAN, error=error, results=results, k=k,
        columns=("AP", "P", *original.pilot.origin.SINGLES), metrics=model.METRICS, keys=model.KEYS,
        corners=model.CORNERS, edges=model.EDGES, npz_sha256=data.encode.sha(f)))


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=("sketchy_1", "sketchy_2"))
    p.add_argument("commit")
    args = p.parse_args()
    run(args.split, args.commit)
