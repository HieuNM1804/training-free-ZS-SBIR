"""Which last-block head information generalizes to a different depiction?"""

import argparse
from collections import defaultdict
from pathlib import Path

import torch
from torch.nn import functional as F

from experiments.held_head_prediction import capture
from experiments.layernorm_fiber import common
from tf_sbir import held_head_prediction as prediction
from tf_sbir import layernorm_fiber as model
from tf_sbir import single_noun

data = common.data
CACHE = capture.CACHE


def load_heads(paths, through):
    by_path = {p: i for i, p in enumerate(paths)}
    assert len(paths) == len(by_path)
    values = torch.empty(len(paths), 12, 64)
    seen = set()
    sig = capture.signature()
    for n in range(through):
        rows = data.evaluate.read(CACHE / f"chunk-{n:04}.json")
        if not any(p in by_path for p in rows):
            continue
        pack = torch.load(capture.DEST / f"{n:04}.pt", mmap=True, weights_only=True)
        recorded = [rows[j] for j in pack["ids"]]
        assert pack["signature"] == (sig, data.encode.rows_digest(recorded))
        pairs = [(j, by_path[p]) for j, p in enumerate(recorded) if p in by_path]
        src, dst = map(list, zip(*pairs))
        assert seen.isdisjoint(dst)
        seen.update(dst)
        values[dst] = pack["heads"][src]
    assert len(seen) == len(paths)
    return values.cuda()


def reference(meta):
    manifest = data.evaluate.read(CACHE / "seen/rows.json")
    photos = [p for p in manifest if p.split("/")[1] == "photo"]
    assert len(photos) == 4096 and data.encode.rows_digest(photos) == meta["ordered_paths_sha256"]
    through = data.evaluate.read(CACHE / "seen/ready.json")["through_chunk"]
    return prediction.HeldHead(load_heads(photos, through))


def transform(fiber, x, heads, memory, nouns, words, role):
    output = defaultdict(list)
    status = {"held_change": memory.verify(heads[:4])}
    err = defaultdict(list)
    proj = fiber.layer.attn.out_proj.weight
    def write(v):
        return F.linear(v.flatten(1), proj)
    def visual(m):
        v = F.normalize(m @ fiber.visual.proj)
        return F.normalize((v - nouns.pmu) @ nouns.pwhite)
    for i in range(0, len(heads), 96):
        sl = slice(i, i + 96)
        sample = heads[sl]
        predicted = memory.predict(sample)
        center = write(memory.mean.unsqueeze(0))
        c, m = x["c"][sl], x["m"][sl]
        err["baseline"].append((sample - memory.mean).square().sum(dim=2))
        for k, pred in predicted.items():
            err[k].append((sample - memory.mean - pred).square().sum(dim=2))
        h = c + m
        fixed = fiber.mlp(h)
        normal = F.normalize(fixed @ fiber.basis)
        z = model.reject(h @ fiber.basis, normal)
        offsets = {k: center + write(t) for k, t in predicted.items()}
        innovation = m - offsets["held"]
        output["visual/held"].append(visual(offsets["held"]))
        output["visual/residual"].append(visual(innovation + center))
        output["visual/permuted"].append(visual(offsets["permuted"]))
        offsets.update(carrier=torch.zeros_like(m), average=center, residual=innovation + center)
        for k, value in offsets.items():
            axis = F.normalize(model.reject((c + value) @ fiber.basis, normal))
            delta = -2 * model.reject(z, axis) @ fiber.basis.T
            for tag, endpoint in (("direct", h), ("frozen", h + fixed)):
                diff = float((fiber.readout(endpoint + delta) - fiber.readout(endpoint)).abs().max())
                status[tag] = max(status.get(tag, 0.), diff)
                assert diff < 1e-4
            u = fiber.apply(h, fixed, delta, "joint")
            shift = 100 * ((u - x["u"][sl]) @ words.T)
            if role == "source":
                local = x["mix"][sl].clamp_min(1e-35).log() + shift
                p = nouns.prior(u, 601, 10).float()
                mass = (.5 * (local + p.clamp_min(1e-35).log())).softmax(1)
                point = F.normalize(nouns.prior(u, 601, 30).float() @ nouns.dual_atoms)
            else:
                mass = (x["lex"][sl].clamp_min(1e-35).log() + shift).softmax(1)
                point = F.normalize(u @ nouns.white)
            output[k + "/mass"].append(mass)
            output[k + "/point"].append(point)
    sums = {k: torch.cat(v).double().sum(0) for k, v in err.items()}
    status["r2_vs_mean"] = {k: float(1 - v.sum() / sums["baseline"].sum()) for k, v in sums.items()}
    status["head_r2"] = {k: (1 - v / sums["baseline"]).tolist() for k, v in sums.items()}
    return {k: torch.cat(v) for k, v in output.items()}, status


@torch.inference_mode()
def run(split):
    data.setup()
    q, g, ql, gl, paths, cls, coverage, idx, meta, e, cov = common.prepare(split, "pilot")
    memory = reference(meta)
    nouns = single_noun.NounMatch(data.ROOT / "baselines/text601_k8_sum", common.capture.reference()[0])
    fiber = model.Fiber(common.capture.reader())
    words = data.word_banks()
    through = data.evaluate.read(CACHE / split / "ready.json")["through_chunk"]
    queries = [paths["sketch"][i] for i in idx]
    left, qe = transform(fiber, q, load_heads(queries, through), memory, nouns, words["source"], "source")
    right, ge = transform(fiber, g, load_heads(paths["photo"], through), memory, nouns, words["target"], "target")
    print(split, qe["r2_vs_mean"], ge["r2_vs_mean"], flush=True)
    hist = defaultdict(list)
    for i in range(0, len(ql), 64):
        sl = slice(i, i + 64)
        b, v, word, like = common.similarities(q, g, cov, sl)
        def put(tag, scores):
            hist[tag].append(data.metric(scores, ql[sl], gl, split, canonical=i % 512 == 0))
        put("base", word * ((b + v) / 2 * like))
        put("visual/original", v)
        for k in left:
            if k.startswith("visual/"):
                direct = left[k][sl] @ right[k].T
                put(k, direct)
                put("fused/" + k, word * ((b + direct) / 2 * like))
            if k.endswith("/mass"):
                key = k.split("/")[0]
                agreement = left[k][sl] @ right[k].T
                cosine = left[key + "/point"][sl] @ right[key + "/point"].T
                put("reflect/" + key, agreement * ((v + cosine) / 2 * like))
    sources = common.sources(Path(__file__), Path(capture.__file__), Path(capture.heads.__file__),
                             Path(prediction.__file__), Path(model.__file__))
    data.save("prediction", split, hist, ql, gl, idx, cls, coverage, meta, sources,
              dict(phase="pilot", query=qe, photo=ge, b1_replay=e))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=data.SPLITS)
    run(p.parse_args().split)
