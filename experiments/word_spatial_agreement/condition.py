"""Does conditioning remove the cost of rewarding image layout?"""

import argparse
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from experiments.conditional_photo_offset import study as prev
from experiments.word_spatial_agreement import study as joint
from tf_sbir import conditional_word_spatial as model, sketched_word_switch as switch
from tf_sbir.text_visual_fusion import TextQuery
from tf_sbir.single_noun import geometry

original, data, ar = prev.original, prev.data, prev.ar
local_agreement_retrieval = prev.local_agreement_retrieval
BRANCH = "research/word-spatial-agreement"
PLAN = ("Conditional follow-up. Keep exactly the same three probes and the same "
        "registered spatial agreement. Condition the photo word law on the observed "
        "spatial agreement to divide out its photo-only word expectation at fixed "
        "sketch detail. Check total probability with the opposite event. Compare "
        "joint, shared, shuffled and uncompressed controls on native B1 and locked G. "
        "Full Sketchy only for locked conditional if both pilot APs exceed 75, mean "
        "AP improves over own and joint, mean source wins beat own, opposite and "
        "shuffled, and total source top-ten hits at least match own. No alternative "
        "selected and no TU before a separate decision.")


def sources():
    return {**joint.sources(), **original.common.sources(Path(__file__), Path(model.__file__))}


@torch.inference_mode()
def run(split, commit, phase):
    data.setup()
    nq, ng, ql, gl, paths, classes, coverage = data.evaluate.load_split(data.base.CACHE, split)
    ids = original.probe.pilot(paths["sketch"]) if phase=="pilot" else np.arange(len(ql))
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
    raw_q, raw_g = nq["native"][ids], ng["native"]
    draw = (100*(raw_q@words["source"].T)).log_softmax(-1).exp()
    photo = (100*(raw_g@words["target"].T)).log_softmax(-1).exp()
    text = data.base.historical()(TextQuery(data.ROOT/"baselines/text601_k8_sum/constants.pt"), raw_q, 601, 30)
    wrong = torch.randperm(601, generator=torch.Generator().manual_seed(42)).cuda()
    hist, results = defaultdict(list), {}
    error = torch.zeros(3, device="cuda")
    support = torch.tensor([1., 0.], device="cuda")
    for i in range(0, len(ids), 32):
        sl = slice(i, i+32)
        kl = prev.reflected_retrieval.gaussian.divergence(q["inverse"][sl], q["logdet"][sl],
                                                         g["covariance"], g["logdet"])
        geom = ((q["point"][sl]@g["point"].T+q["visual"][sl]@g["visual"].T)/2)*(-kl).exp()
        base = text[sl]@raw_g.T
        panels = defaultdict(list)
        for j in range(0, len(gl), 512):
            ix = slice(j, j+512)
            block = {key: v[ix] for key, v in g.items()}
            spatial = model.spatial(q["detail"][sl], block)
            for arm, score, p, y in (("native", base[:, ix], draw[sl], photo[ix]),
                                    ("locked", geom[:, ix], q["lexical"][sl], g["lexical"][ix])):
                z, mass = model.scores(p, y, score, spatial, wrong)
                other = (1-mass)*z["opposite"]
                error = torch.maximum(error, torch.stack((
                    (mass*z["conditional"]+other-z["own"]).abs().max(),
                    (mass*z["conditional"]-.5*z["joint"]).abs().max(),
                    (mass*z["own"]-.5*z["shared"]).abs().max())))
                support = torch.stack((torch.minimum(support[0], mass.min()), torch.maximum(support[1], mass.max())))
                for k, v in z.items():
                    panels[arm+"_"+k].append(v)
        labels = ql[ids[sl]]
        for key in model.KEYS:
            score = torch.cat(panels[key], 1)
            assert torch.isfinite(score).all()
            ap = data.metric(score, labels, gl, split, canonical=i%4096==0)
            diag = original.pilot.origin.rows(score, source[sl], labels.cuda(), gl.cuda()).cpu()
            hist[key].append(torch.cat((ap, diag), 1))
        if i%256==0:
            print("queries", i, flush=True)
    arrays = dict(query_index=ids, class_id=ql[ids].numpy(), source_id=source.cpu().numpy())
    for key in model.KEYS:
        z = arrays[key] = torch.cat(hist[key]).numpy()
        results[key] = dict(**original.summarize(z), win=float(z[:, 5].mean(dtype=float)))
        print(key, results[key], flush=True)
    assert error.max()<2e-6 and support[0]>0 and support[1]<1, (error, support)
    f = data.OUT/f"condition-{phase}-{split}.npz"
    np.savez_compressed(f, **arrays)
    data.encode.write_json(f.with_suffix(".json"), dict(
        split=split, classes=classes, queries=len(ql), photos=len(gl), coverage=coverage,
        device=torch.cuda.get_device_name(), seed=42, anchors=len(refs), bank=digest, commit=commit,
        branch=BRANCH, sources=sources(), plan=PLAN, results=results, keys=model.KEYS,
        support=support.tolist(), errors=error.tolist(),
        phase=phase, panel=len(ids), columns=("AP", "P", *original.pilot.origin.SINGLES),
        npz_sha256=data.encode.sha(f)))


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=("sketchy_1", "sketchy_2"))
    p.add_argument("commit")
    p.add_argument("--phase", choices=("pilot", "full"), default="pilot")
    args = p.parse_args()
    run(args.split, args.commit, args.phase)
