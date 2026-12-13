"""Privileged causal probes only. Keep donor IDs out of the retrieval method."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.layernorm_fiber import common, study
from experiments.query_cue_dependence import crossover
from tf_sbir import layernorm_fiber as model

data = common.data


def matched_rotation(h, fixed, basis, target, cosine, sine):
    normal = F.normalize(fixed @ basis)
    initial = model.reject(h @ basis, normal)
    unit = F.normalize(initial)
    target = model.reject(target @ basis, normal)
    tangent = model.reject(target, unit)
    assert (tangent.norm(dim=1) > 1e-5 * target.norm(dim=1)).all()
    direction = F.normalize(tangent)
    step = (cosine - 1) * initial + sine * initial.norm(dim=1, keepdim=True) * direction
    return step @ basis.T


@torch.inference_mode()
def run(split):
    data.setup()
    q, g, ql, gl, paths, classes, coverage, idx, meta, err, cov = common.prepare(split, "full")
    reader = common.capture.reader()
    fiber = model.Fiber(reader)
    text = data.word_banks()["source"]
    ref, ids, mask = data.source_photos(paths, g["p"])
    source = torch.from_numpy(ids[:, 0]).cuda()
    perm, _ = crossover.make_assignments(paths["sketch"], ql.numpy(), 0)
    eligible = perm["instance"] != idx
    query = q["c"] + q["m"]
    photo = g["c"] + g["m"]
    donors = {"source": photo[source], "class": photo[source[perm["class"]]],
              "other": photo[source[perm["other_class"]]], "redraw": query[perm["instance"]]}
    hist = defaultdict(list)
    features = defaultdict(list)
    maxima = defaultdict(float)
    for i in range(0, len(ql), 64):
        sl = slice(i, i + 64)
        h = query[sl]
        fixed = fiber.mlp(h)
        basis = fiber.basis
        initial = model.reject(h @ basis, F.normalize(fixed @ basis))
        # Give all donors the angle of the image's own carrier intervention.
        delta = model.orbit(h, q["c"][sl], fixed, basis)["toward"]
        moved = initial + delta @ basis
        cosine = (F.normalize(moved) * F.normalize(initial)).sum(1, keepdim=True).clamp(-1, 1)
        sine = (1 - cosine.square()).clamp_min(0).sqrt()
        b, v, _, like = common.similarities(q, g, cov, sl)
        geometry = ((b + v) / 2) * like
        # The singleton has no valid permutation. Score its original state
        # in every diagnostic arm and preserve its row in the full evaluation.
        valid = torch.from_numpy(eligible[sl]).to(h.device)
        changes = {}
        for k, t in donors.items():
            rotated = torch.zeros_like(h)
            rotated[valid] = matched_rotation(h[valid], fixed[valid], basis, t[sl][valid],
                                              cosine[valid], sine[valid])
            changes[k] = rotated
        delta = delta * valid[:, None]
        changes["carrier"] = delta
        changes["base"] = torch.zeros_like(h)
        for name, step in changes.items():
            if name != "base":
                distance = (step.norm(dim=1) - delta.norm(dim=1)).abs() / h.norm(dim=1)
                maxima["relative_distance"] = max(maxima["relative_distance"], float(distance.max()))
            for key, a in (("direct", h), ("frozen", h + fixed)):
                discrepancy = (fiber.readout(a + step) - fiber.readout(a)).abs().max()
                maxima[key] = max(maxima[key], float(discrepancy))
            u = fiber.apply(h, fixed, step, "joint") if name != "base" else q["u"][sl]
            off = 50 * ((u - q["u"][sl]) @ text.T)
            p = (q["lex"][sl].clamp_min(1e-35).log() + off).softmax(1) if name != "base" else q["lex"][sl]
            p = torch.where(valid[:, None], p, q["lex"][sl])
            target = ref[sl]
            rank = 1 + (p > p.gather(1, target.argmax(1, keepdim=True))).sum(1)
            now = torch.stack((rank.float(), (rank == 1).float(), (u * g["u"][source[sl]]).sum(1),
                               (p.argmax(1) != q["lex"][sl].argmax(1)).float(),
                               (u - q["u"][sl]).norm(dim=1)), dim=1)
            features[name].append(now.cpu())
            score = (p @ g["lex"].T) * geometry
            hist[name].append(data.metric(score, ql[sl], gl, split, canonical=i % 4096 == 0))
        if i % 4096 == 0:
            print(split, i, dict(maxima), flush=True)
    assert max(maxima.values()) < 1e-4
    a = {k: torch.cat(v).numpy()[eligible, 0] for k, v in hist.items()}
    ci = {k + "-" + t: data.base.ci(a[k], a[t], ql.numpy()[eligible])
          for k, t in (("source", "class"), ("class", "other"), ("class", "base"),
                       ("source", "base"), ("redraw", "base"), ("carrier", "base"))}
    extra = {"row/" + k: torch.cat(v).numpy() for k, v in features.items()}
    means = {k: v[eligible].mean(0, dtype=np.float64).tolist() for k, v in extra.items()}
    extra.update(eligible=eligible, source_row_id=ids[:, 0], **{"permutation/" + k: v for k, v in perm.items()})
    data.save("matched-sphere", split, hist, ql, gl, idx, classes, coverage, meta,
              {**study.sources(), **common.sources(Path(__file__), Path(crossover.__file__))},
              dict(privileged_diagnostic=True, max_error=dict(maxima), b1_replay=err,
                   eligible=int(eligible.sum()), multi_source=int((mask.sum(1) > 1).sum()), paired_95ci=ci,
                   eligible_map={k: float(100 * v.mean(dtype=np.float64)) for k, v in a.items()},
                   columns=["rank_of_source_word", "source_top1", "source_cosine", "changed_word", "native_distance"],
                   feature_means=means), extra)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=data.SPLITS)
    run(parser.parse_args().split)
