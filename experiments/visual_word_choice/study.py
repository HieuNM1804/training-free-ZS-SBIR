"""Can an independently drawn visual comparison adjudicate between two sketch noun proposals?"""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.conditional_photo_offset import study as prev
from tf_sbir import visual_word_choice as model
from tf_sbir.single_noun import geometry

original, data, ar = prev.original, prev.data, prev.ar
local_agreement_retrieval = prev.local_agreement_retrieval
BRANCH = "research/visual-word-choice"
PLAN = ("Two iid nouns drawn from the locked lexical distribution each propose a seen photo "
        "with probability proportional to that photo's support for the noun. Prefer whichever "
        "reference is more similar to the sketch in the static visual readout. Ties fair. "
        "Use the exact marginal winner distribution in place of the original sketch lexical. "
        "No sampling, new parameters, target-gallery or label information. Only visual may "
        "advance. Require AP on each pilot >75, mean AP higher than original, loser, shuffled "
        "and text control, fewer total zero-hit queries than original and no decrease in mean "
        "within-class source wins. Report uniform opponents and disjoint bank halves. "
        "Pivotal events are indexed only after scoring, for interpretation.")


def sources():
    return {**prev.sources(), **original.common.sources(Path(__file__), Path(model.__file__))}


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
    anchors = prev.extract(encoder, filters, refs, "photo")
    mu, white, _ = geometry(anchors["visual"].cpu())
    g = prev.extract(encoder, filters, paths["photo"], "photo")
    g["visual"] = F.normalize((g["visual"]-mu) @ white, dim=-1)
    anchors["visual"] = F.normalize((anchors["visual"]-mu) @ white, dim=-1)
    paths_q = [paths["sketch"][i] for i in ids]
    queries = prev.extract(encoder, filters, paths_q, "sketch")
    queries["visual"] = F.normalize((queries["visual"]-mu) @ white, dim=-1)
    hist, results, energies, errors, differences, choices = defaultdict(list), {}, [], [], [], []
    for i in range(0, len(ids), 64):
        sl = slice(i, i+64)
        q = {k: item[sl] for k, item in queries.items() if k != "lexical"}
        visual = q["visual"] @ anchors["visual"].T
        text = q["point"] @ anchors["point"].T
        fields, chance, energy, diff, err = model.outcomes(queries["lexical"][sl], anchors["lexical"], visual, text)
        assert err.max() < 1e-8 and torch.isfinite(energy).all()
        assert not any(p.requires_grad or p.grad is not None for p in encoder.reader.visual.parameters())
        energies.append(energy.cpu())
        errors.append(err)
        choices.append(chance.cpu().numpy())
        differences.append(diff.cpu())
        scores = {k: encoder.scores(dict(**q, lexical=value), g) for k, value in fields.items()}
        for name, score in scores.items():
            assert torch.isfinite(score).all()
            ap = data.metric(score, ql[ids[sl]], gl, split, canonical=i % 4096 == 0)
            diag = original.pilot.origin.rows(score, source[sl], ql[ids[sl]].cuda(), gl.cuda()).cpu()
            hist[name].append(torch.cat((ap, diag), 1))
        if i % 1024 == 0:
            print("queries", i, flush=True)
    arrays = dict(query_index=ids, class_id=ql[ids].numpy(), source_id=source.cpu().numpy(),
                  energy=torch.cat(energies).numpy())
    arrays["disagreement"] = torch.cat(differences).numpy()
    file = Path("/kaggle/working/single-word-fragility/results")/f"deletions-{split}.npz"
    audit = data.evaluate.read(file.with_suffix(".json"))
    assert data.encode.sha(file) == audit["npz_sha256"]
    with np.load(file) as old:
        hit = old["local_counts"][ids, 0] < audit["k"]
        flips = np.unpackbits(old["local_bits"][ids], axis=1, count=601).astype(bool) != hit[:, None]
        row, word = np.nonzero(flips)
        arrays.update(events=row, word=word, needed=hit[row], probability=np.concatenate(choices)[row, word],
                      lexical=queries["lexical"].cpu().numpy()[row, word])
    for key, pieces in hist.items():
        z = arrays[key] = torch.cat(pieces).numpy()
        results[key] = dict(**original.summarize(z), win=float(z[:, 5].mean(dtype=float)))
        print(key, results[key], flush=True)
    f = data.OUT/f"choice-{phase}-{split}.npz"
    np.savez_compressed(f, **arrays)
    data.encode.write_json(f.with_suffix(".json"), dict(
        split=split, classes=classes, queries=len(ql), photos=len(gl), coverage=coverage,
        device=torch.cuda.get_device_name(), seed=42, anchors=len(refs), bank=digest, commit=commit,
        branch=BRANCH, sources=sources(), plan=PLAN, results=results, phase=phase, panel=len(ids),
        deletions=data.encode.sha(file), keys=list(results), error=torch.stack(errors).amax(0).tolist(), columns=("AP", "P", *original.pilot.origin.SINGLES),
        npz_sha256=data.encode.sha(f)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=("sketchy_1", "sketchy_2"))
    p.add_argument("commit")
    p.add_argument("--phase", choices=("pilot", "full"), default="pilot")
    args = p.parse_args()
    run(args.split, args.commit, args.phase)
