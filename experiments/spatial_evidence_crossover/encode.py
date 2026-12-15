"""One immutable pass per original. No pairing information enters these encoders."""

import argparse
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn import functional as F

from experiments.layernorm_fiber import routes
from experiments.word_spatial_agreement import side
from tf_sbir import single_noun, spatial_condition_side as checks

original, data, ar, prev = side.original, side.data, side.ar, side.prev
maps, switch, local = side.original_map, side.switch, side.local_agreement_retrieval
BRANCH = "research/spatial-evidence-crossover"
PLAN = ("Full paired Sketchy diagnostics after side pilot. No model selection or TU. "
        "H1: more than half of the locked signed gap in Gini and TV (sketch minus photo) "
        "is imposed by the unequal lexical heads. Average the two orders of changing image "
        "and head. Separate the prompt, prior and patch steps. H2: log(Z_photo/Z_sketch) "
        "remains positive with identical native prompts and native heads when using the photo "
        "map, and reverses with the sketch map, for each common template. H3: for the locked "
        "heads, the log-ratio favors the real source above chance versus other source "
        "photos of the same class. Compare with the photo term alone, word shuffle and "
        "non-source distractors. Use each split separately. Retain all official rows.")
LAWS = ("native_d", "native_p", "reflected_d", "reflected_p", "prior", "combined", "local")
CACHE = Path("encoded")


def sources():
    return {**side.sources(), **original.common.sources(
        Path(__file__), Path(routes.__file__), Path(single_noun.__file__), Path(checks.__file__))}


def inspect(encoder, pixels, role, filters, mu, white, words):
    records, static = [], []
    decompose = switch.evidence.decompose

    def tap(reader, images):
        value = decompose(reader, images)
        records.append(value)
        return value

    def hook(module, inputs, y):
        static.append(original.model.read(encoder.reader, y[1:], filters))

    handle = encoder.reader.blocks[-2].register_forward_hook(hook)
    try:
        with patch.object(switch.evidence, "decompose", tap):
            c, m, u, _, mass, total, values, cov = encoder._read(pixels)
    finally:
        handle.remove()
    assert len(records)==len(static)==1
    h, _ = routes.candidate(encoder.fiber, c, m, "exchange")
    draw, photo = encoder.nouns.draw, encoder.nouns.photo
    laws = {}
    for name, template in (("d", draw), ("p", photo)):
        raw = (100*(u@template.T)).softmax(1)
        step = 100*((h-u)@template.T)
        laws["native_"+name] = raw
        laws["reflected_"+name] = (raw.clamp_min(1e-35).log()+step).softmax(1)
    prior = laws["prior"] = encoder.nouns.prior(h, 601, 10).float()
    laws["combined"] = F.normalize((prior*laws["reflected_d"]).sqrt(), dim=1, p=1)
    laws["local"] = local.local_agreement(u, h, prior, mass, total, values, draw)
    p = torch.stack([laws[k] for k in LAWS], 1)
    assert torch.isfinite(p).all() and p.min()>=0 and (p.sum(-1)-1).abs().max()<1e-5
    out = dict(law=p, detail=switch.detail(pixels)/7,
               visual=F.normalize((static[0]-mu)@white, dim=1), logdet=cov[2].cuda())
    if role=="sketch":
        out["point"] = F.normalize(encoder.nouns.prior(h, 601, 30).float()@encoder.nouns.dual_atoms)
        out["inverse"] = cov[1].cuda()
    else:
        out["point"] = F.normalize(h@encoder.nouns.white)
        out["covariance"] = cov[0].cuda()
    for name, prompt in (("d", "source"), ("p", "target")):
        spatial = maps.projected(*records[0][:3], words[prompt])
        out["profile_"+name] = spatial["profile"]
        if "basis" in out:
            assert (out["basis"]-spatial["basis"]).abs().max()<1e-5
        out["basis"] = spatial["basis"]
    return out


@torch.inference_mode()
def run(split, commit):
    data.setup()
    _, _, ql, gl, paths, classes, coverage = data.evaluate.load_split(data.base.CACHE, split)
    raw, digest = original.common.capture.reference()
    bank = original.pilot.reference.bank
    rows = data.evaluate.read(original.pilot.reference.CACHE/"seen/rows.json")
    assert data.encode.rows_digest(rows)==bank.SEEN
    refs = [r for r in rows if r.split("/")[1]=="photo"]
    assert len(refs)==4096 and [bank.row_id(p) for p in refs]==raw["ids"]
    checkpoint = next(Path("/kaggle/input/datasets/nguynminhhiuu/clipvit32").rglob("ViT-B-32.pt"))
    encoder = local.LocalAgreementRetrieval(checkpoint, data.base.REF/"anchors.pt")
    filters = original.model.filters(encoder.reader)
    anchors = prev.extract(encoder, filters, refs, "photo")
    mu, white, _ = single_noun.geometry(anchors["visual"].cpu())
    del anchors
    words = data.word_banks()
    CACHE.mkdir(exist_ok=True)
    meta = dict(split=split, classes=classes, queries=len(ql), photos=len(gl), coverage=coverage,
                device=torch.cuda.get_device_name(), seed=42, anchors=len(refs), bank=digest,
                encoder_commit=commit, branch=BRANCH, sources=sources(), plan=PLAN, laws=LAWS, tensors={})
    for role in ("photo", "sketch"):
        store = defaultdict(list)
        for i, pixels in enumerate(ar.earlier.batches(paths[role])):
            for k, v in inspect(encoder, pixels, role, filters, mu, white, words).items():
                store[k].append(v)
            if i%64==0:
                print(split, role, i, flush=True)
        assert not any(p.requires_grad or p.grad is not None for p in encoder.reader.visual.parameters())
        f = CACHE/f"{split}-{role}.pt"
        torch.save({k:torch.cat(items).cpu() for k, items in store.items()}, f)
        meta["tensors"][role] = data.encode.sha(f)
        print("saved", role, f.stat().st_size, flush=True)
        store.clear()
    data.encode.write_json(CACHE/f"{split}.json", meta)
    print("ready", split, flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=("sketchy_1", "sketchy_2"))
    parser.add_argument("commit")
    args = parser.parse_args()
    run(args.split, args.commit)
