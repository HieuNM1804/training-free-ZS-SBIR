"""Restore the full affine message and test dependence of the query benefit on value origin."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.value_origin_invariance import study
from tf_sbir import value_origin_message as model
from tf_sbir.single_noun import geometry

original, data, ar = study.original, study.data, study.ar
local_agreement_retrieval, BRANCH = study.local_agreement_retrieval, study.BRANCH
PLAN = ("Is the visual AP improvement from fixing the sketch CLS robust to the value origin? "
        "Hold each photo at its corresponding fixed readout, condition all weights on patches, "
        "and compare fixed minus current for each origin. Exact full attention update restores "
        "both value and output bias before projection. Only that candidate with fixed queries "
        "may advance if both combined APs >75, both mean visual and combined AP increase versus "
        "original fixed, and no more total combined misses. No selecting a shift.")


def sources():
    return {**study.sources(), **original.common.sources(Path(__file__), Path(model.__file__))}


def extract(encoder, filters, paths, role):
    out, errors = defaultdict(list), []
    for i, pixels in enumerate(ar.earlier.batches(paths)):
        table = []
        def capture(layer, inputs, output):
            table.append(model.capture(encoder.reader, output, filters, role, check=i%96 == 0))
        hook = encoder.reader.blocks[-2].register_forward_hook(capture)
        try:
            features = encoder.encode(pixels, role)
        finally:
            hook.remove()
        (raw, offset, bias, error), = table
        if error is not None:
            errors.append(error)
        features.update(raw)
        for k, v in features.items():
            out[k].append(v)
        if i%96 == 0:
            print(role, i, flush=True)
    return {k: torch.cat(v) for k, v in out.items()}, offset, bias, torch.stack(errors).amax(0)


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
    anchors, offset, bias, aerr = extract(encoder, filters, refs, "photo")
    q, b, qb, qerr = extract(encoder, filters, query_paths, "sketch")
    g, c, gb, gerr = extract(encoder, filters, paths["photo"], "photo")
    assert torch.equal(b, offset) and torch.equal(c, offset)
    assert torch.equal(qb, bias) and torch.equal(gb, bias)
    errors = torch.stack((aerr, qerr, gerr)).amax(0)
    assert errors.max() < 1e-4, errors
    assert not any(p.requires_grad or p.grad is not None for p in encoder.reader.visual.parameters())
    params = {k: geometry(x)[:2] for k, x in model.views(anchors["fixed"], offset, bias).items()}
    def representations(y):
        return {k: F.normalize((x-params[k][0]) @ params[k][1]) for k, x in model.views(y, offset, bias).items()}
    vg = representations(g["fixed"])
    vq = {k+"_"+t: x for t in ("fixed", "current") for k, x in representations(q[t]).items()}
    print("offset, bias", offset.norm().item(), bias.norm().item(), "errors", errors.tolist(), flush=True)
    hist = defaultdict(list)
    for i in range(0, len(ids), 64):
        sl = slice(i, i+64)
        one = {k: v[sl] for k, v in q.items()}
        for tag in vq:
            one["visual"] = vq[tag][sl]
            g["visual"] = vg[tag.split("_")[0]]
            scores = {"visual": one["visual"] @ g["visual"].T, "combined": encoder.scores(one, g)}
            for kind, score in scores.items():
                assert torch.isfinite(score).all()
                ap = data.metric(score, ql[ids[sl]], gl, split, canonical=i%4096 == 0)
                diag = original.pilot.origin.rows(score, source[sl], ql[ids[sl]].cuda(), gl.cuda()).cpu()
                hist[tag+"_"+kind].append(torch.cat((ap, diag), 1))
    arrays = dict(query_index=ids, class_id=ql[ids].numpy(), source_id=source.cpu().numpy())
    results = {}
    for key, pieces in hist.items():
        z = arrays[key] = torch.cat(pieces).numpy()
        results[key] = dict(**original.summarize(z), win=float(z[:, 5].mean(dtype=float)))
        print(key, results[key], flush=True)
    f = data.OUT/f"message-{phase}-{split}.npz"
    np.savez_compressed(f, **arrays)
    data.encode.write_json(f.with_suffix(".json"), dict(
        split=split, classes=classes, queries=len(ql), photos=len(gl), coverage=coverage,
        device=torch.cuda.get_device_name(), seed=42, anchors=len(refs), bank=digest, commit=commit,
        branch=BRANCH, sources=sources(), plan=PLAN, results=results, error=errors.tolist(), phase=phase,
        bias=bias.norm().item(), offset=offset.norm().item(), keys=list(vq),
        panel=len(ids), columns=("AP", "P", *original.pilot.origin.SINGLES), npz_sha256=data.encode.sha(f)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=("sketchy_1", "sketchy_2"))
    p.add_argument("commit")
    p.add_argument("phase", choices=("pilot", "full"), default="pilot", nargs="?")
    args = p.parse_args()
    run(args.split, args.commit, args.phase)
