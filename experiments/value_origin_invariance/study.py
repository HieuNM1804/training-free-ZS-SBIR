"""Does the arbitrary LayerNorm origin alter the read despite unchanged CLIP activations?"""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.conditional_photo_offset import study as prev
from tf_sbir import value_origin_invariance as model
from tf_sbir.single_noun import geometry

original, data, ar = prev.original, prev.data, prev.ar
local_agreement_retrieval = prev.local_agreement_retrieval
BRANCH = "research/value-origin-invariance"
PLAN = ("LayerNorm shift with exact compensating QKV biases keeps all CLIP computations after QKV. "
        "The patch message omitting value bias moves by a constant. Test both directions of the "
        "checkpoint beta shift, with and without unit normalization before reference whitening. "
        "Primary: whiten the raw message before any normalization. Pilot advances only if mean "
        "visual and mean combined AP exceed original, both combined APs above 75, no increase "
        "in total combined misses, and the new scores are invariant to both shifts. "
        "Every route uses its own transform on the same fixed seen bank. No alternative selected.")


def sources():
    return {**prev.sources(), **original.common.sources(Path(__file__), Path(model.__file__))}


def extract(encoder, filters, paths, role):
    out, errors = defaultdict(list), []
    for i, pixels in enumerate(ar.earlier.batches(paths)):
        table = []
        def capture(layer, inputs, output):
            table.append(model.features(encoder.reader, output[1:], filters, check=i%96 == 0))
        hook = encoder.reader.blocks[-2].register_forward_hook(capture)
        try:
            features = encoder.encode(pixels, role)
        finally:
            hook.remove()
        (raw, offset, error), = table
        if error is not None:
            errors.append(error)
        features["raw"] = raw
        for k, v in features.items():
            out[k].append(v)
        if i%96 == 0:
            print(role, i, flush=True)
    return {k: torch.cat(v) for k, v in out.items()}, offset, torch.stack(errors).amax(0)


def encode(rows, offset, params=None):
    draws = model.views(rows["raw"], offset)
    if params is None:
        params = {k: geometry(x)[:2] for k, x in draws.items()}
    reps, norms = {}, []
    for k, x in draws.items():
        mu, white = params[k]
        reps[k] = F.normalize((x-mu) @ white, dim=-1)
        norms.append((x-mu).norm(dim=1))
    error = torch.stack([(reps[k]-reps["quotient"]).abs().max() for k in model.KEYS[4:]])
    x = rows["raw"]
    cosine = lambda left, right: F.cosine_similarity(left, right, dim=1)
    stats = torch.stack((x.norm(dim=1), cosine(x, offset[None]),
                         cosine(reps["original"], reps["folded"]), cosine(reps["original"], reps["mirror"]),
                         cosine(reps["original"], reps["quotient"]), *norms[:4]), dim=1)
    return reps, params, error, stats


@torch.inference_mode()
def run(split, commit, phase):
    data.setup()
    _, _, ql, gl, paths, classes, coverage = data.evaluate.load_split(data.base.CACHE, split)
    ids = original.probe.pilot(paths["sketch"]) if phase == "pilot" else np.arange(len(ql))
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
    query_paths = [paths["sketch"][i] for i in ids]
    anchors, offset, aerr = extract(encoder, filters, refs, "photo")
    q, b, qerr = extract(encoder, filters, query_paths, "sketch")
    g, c, gerr = extract(encoder, filters, paths["photo"], "photo")
    assert torch.equal(b, offset) and torch.equal(c, offset)
    _, params, e0, za = encode(anchors, offset)
    vq, _, e1, zq = encode(q, offset, params)
    vg, _, e2, zg = encode(g, offset, params)
    errors = torch.cat((torch.stack((aerr, qerr, gerr)).amax(0), torch.stack((e0, e1, e2)).amax(0)))
    assert errors.max() < 1e-4, errors
    assert not any(p.requires_grad or p.grad is not None for p in encoder.reader.visual.parameters())
    print("offset", offset.norm().item(), "errors", errors.tolist(), flush=True)
    differences = []
    hist = defaultdict(list)
    for i in range(0, len(ids), 64):
        sl = slice(i, i+64)
        one = {k: v[sl] for k, v in q.items()}
        unchanged = {}
        for tag in model.KEYS:
            one["visual"] = vq[tag][sl]
            g["visual"] = vg[tag]
            scores = {"visual": one["visual"] @ g["visual"].T, "combined": encoder.scores(one, g)}
            for kind, score in scores.items():
                assert torch.isfinite(score).all()
                if tag == "quotient":
                    unchanged[kind] = score
                elif tag.startswith("quotient_"):
                    differences.append((score-unchanged[kind]).abs().max())
                ap = data.metric(score, ql[ids[sl]], gl, split, canonical=i%4096 == 0)
                diag = original.pilot.origin.rows(score, source[sl], ql[ids[sl]].cuda(), gl.cuda()).cpu()
                hist[tag+"_"+kind].append(torch.cat((ap, diag), 1))
    diff = torch.stack(differences).max().item()
    assert diff < 1e-4
    arrays = dict(sketch=zq.cpu().numpy(), photo=zg.cpu().numpy(), seen=za.cpu().numpy(), query_index=ids, class_id=ql[ids].numpy(), source_id=source.cpu().numpy())
    results = {}
    for key, pieces in hist.items():
        z = arrays[key] = torch.cat(pieces).numpy()
        results[key] = dict(**original.summarize(z), win=float(z[:, 5].mean(dtype=float)))
        print(key, results[key], flush=True)
    f = data.OUT/f"origins-{phase}-{split}.npz"
    np.savez_compressed(f, **arrays)
    data.encode.write_json(f.with_suffix(".json"), dict(
        split=split, classes=classes, queries=len(ql), photos=len(gl), coverage=coverage,
        device=torch.cuda.get_device_name(), seed=42, anchors=len(refs), bank=digest, commit=commit,
        branch=BRANCH, sources=sources(), plan=PLAN, results=results, error=errors.tolist(), phase=phase,
        delta=diff, offset=offset.norm().item(), keys=list(model.KEYS),
        panel=len(ids), columns=("AP", "P", *original.pilot.origin.SINGLES), npz_sha256=data.encode.sha(f)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=("sketchy_1", "sketchy_2"))
    p.add_argument("commit")
    p.add_argument("phase", choices=("pilot", "full"), default="pilot", nargs="?")
    args = p.parse_args()
    run(args.split, args.commit, args.phase)
