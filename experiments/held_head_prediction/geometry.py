"""Locate any gap between average class contrast and actual full-gallery retrieval."""

import argparse
from collections import defaultdict
from pathlib import Path

import torch
from torch.nn import functional as F

from experiments.held_head_prediction import study
from experiments.layernorm_fiber import routes
from tf_sbir import single_noun


data = study.data
common = study.common


def encode(heads, memory, nouns, fiber):
    fields = defaultdict(list)
    out = fiber.layer.attn.out_proj.weight
    proj = fiber.visual.proj
    for x in heads.split(96):
        pred = memory.predict(x, False)["held"]
        observed = x - memory.mean
        for name, z in (("observed", observed), ("pred", pred), ("residual", observed - pred)):
            message = F.linear(z.flatten(1), out)
            raw = F.normalize(F.linear((z + memory.mean).flatten(1), out) @ proj)
            maps = {"heads": F.normalize(z, dim=2).flatten(1),
                    "concat": z.flatten(1), "message": message, "projected": message @ proj,
                    "centered": raw - nouns.pmu, "white": (raw - nouns.pmu) @ nouns.pwhite}
            for key, v in maps.items():
                fields[name + "/" + key].append(F.normalize(v))
    return {k: torch.cat(v) for k, v in fields.items()}


@torch.inference_mode()
def run(split):
    data.setup()
    q, g, ql, gl, paths, cls, coverage, idx, meta, err, cov = common.prepare(split, "pilot")
    memory = study.reference(meta)
    nouns = single_noun.NounMatch(data.ROOT / "baselines/text601_k8_sum", common.capture.reference()[0])
    fiber = study.model.Fiber(common.capture.reader())
    words = data.word_banks()
    through = data.evaluate.read(study.CACHE / split / "ready.json")["through_chunk"]
    a = encode(study.load_heads([paths["sketch"][i] for i in idx], through), memory, nouns, fiber)
    b = encode(study.load_heads(paths["photo"], through), memory, nouns, fiber)
    max_error = max(float((x["observed/white"] - y["v"]).abs().max()) for x, y in ((a, q), (b, g)))
    assert max_error < 1e-4, max_error
    left, _ = routes.tables(fiber, nouns, q, words["source"], "source", "exchange")
    right, _ = routes.tables(fiber, nouns, g, words["target"], "target", "exchange")
    hist = defaultdict(list)
    margins = defaultdict(list)
    for i in range(0, len(ql), 64):
        sl = slice(i, i + 64)
        _, v, _, like = common.similarities(q, g, cov, sl)
        lex = left["updated"][sl] @ right["lex"].T
        text = left["t"][sl] @ right["h"].T
        def put(tag, score):
            hist[tag].append(data.metric(score, ql[sl], gl, split, canonical=i == 0))
        put("baseline", lex * ((v + text) / 2 * like))
        for name in a:
            image = a[name][sl] @ b[name].T
            put("image/" + name, image)
            put("joint/" + name, lex * ((image + text) / 2 * like))
            # Labels enter only in diagnostics after computing both scores.
            hits = (ql[sl, None] == gl[None, :]).to(image.device)
            true = (image * hits).sum(1) / hits.sum(1)
            false = (image * ~hits).sum(1) / (~hits).sum(1)
            hard = image.masked_fill(hits, -torch.inf).topk(100, dim=1).values.mean(1)
            margins[name].append(torch.stack((true, false, hard), dim=1).cpu())
    extra = {"similarity/" + k: torch.cat(v).numpy() for k, v in margins.items()}
    means = {k: a.mean(0, dtype=float).tolist() for k, a in extra.items()}
    src = common.sources(Path(__file__), Path(study.__file__), Path(study.capture.__file__), Path(routes.__file__),
                         Path(study.prediction.__file__), Path(study.model.__file__), Path(study.capture.heads.__file__))
    data.save("geometry", split, hist, ql, gl, idx, cls, coverage, meta, src,
              dict(phase="pilot", b1_replay=err, max_error=max_error, means=means,
                   columns=["same_mean", "other_mean", "top_100_other_mean"]), extra)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=data.SPLITS)
    run(p.parse_args().split)
