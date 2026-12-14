"""Does the matched-source margin already exist before the first attention update?"""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.relation_origin import capture
from experiments.patch_relation_geometry import study as previous


data, model = capture.data, capture.model
CACHE = capture.CACHE
SINGLES = ("source", "same", "other", "win", "within_rank", "full_rank", "class_top")
PROXIES = ("share", "layer00", "pc1", "radius")
TERMS = ("parallel_parallel", "parallel_orthogonal", "orthogonal_parallel", "orthogonal_orthogonal")


def sources():
    return {**capture.sources(), **previous.sources(), **previous.original.capture.common.sources(Path(__file__))}


def load(paths, split, subset=None):
    first = data.evaluate.read(CACHE/"seen/ready.json")["through_chunk"]
    end = data.evaluate.read(CACHE/split/"ready.json")["through_chunk"]
    mapping = {p:i for i,p in enumerate(paths)}
    assert len(mapping) == len(paths)
    seen, features = set(), {}
    code = capture.sources()
    for n in range(first, end):
        names = data.evaluate.read(CACHE/f"chunk-{n:04}.json")
        pairs = [(j, mapping[p]) for j,p in enumerate(names) if p in mapping]
        if not pairs:
            continue
        pack = torch.load(capture.DEST/f"{n:04}.pt", weights_only=True, mmap=True)
        assert pack["signature"] == (data.encode.rows_digest(names), code)
        src, dst = map(list, zip(*pairs))
        assert seen.isdisjoint(dst)
        seen.update(dst)
        for name, rows in pack["fields"].items():
            if subset is not None and name not in subset:
                continue
            if name not in features:
                features[name] = rows.new_empty((len(paths), rows.size(1)), device="cuda")
            features[name][dst] = rows[src].cuda()
    assert len(seen) == len(paths)
    return features


def rows(score, src, labels, gallery):
    match = labels[:, None] == gallery[None]
    own = score.gather(1, src[:, None])
    loss = (score > own).float()+.5*(score == own)
    ranks = loss.sum(1)+.5
    within = (loss*match).sum(1)+.5
    n = match.sum(1)-1
    win = 1.-(within-1)/n
    top = score == score.max(1, keepdim=True).values
    category = (top & match).sum(1) / top.sum(1)
    same = ((score*match).sum(1)-own[:, 0])/n
    other = (score*(~match)).sum(1)/(~match).sum(1)
    return torch.stack([own[:, 0],same,other,win,within,ranks,category], 1)


def avg(x):
    return x.double().mean(0).cpu().tolist()


def report(scores, src, labels, gallery):
    n = len(src)
    original = scores["layer08"]
    results, arrays = {}, {}
    for name, value in scores.items():
        if name == "pc_share":
            continue
        left, right = value[:n], value[n:]
        z = torch.cat([rows(left[i:i+256] @ right.T, src[i:i+256], labels[i:i+256], gallery)
                       for i in range(0, n, 256)])
        sim = (value*original).sum(1)
        length = value.norm(dim=1)
        shared = torch.stack([sim, length], 1)
        stat = dict(means=avg(z), full=int((z[:,5]<11).sum()), within=int((z[:,4]<11).sum()),
                    sketch=avg(shared[:n]), photo=avg(shared[n:]), squared=avg(torch.stack([
                    sim[:n].square().mean(), sim[n:].square().mean()])[None]))
        arrays[name] = z.cpu().numpy()
        results[name] = stat
        a, b, c, win = stat["means"][:4]
        print(name, "hit10", stat["full"], stat["within"], "margins", round(a-b, 5), round(b-c,5),
              "win", round(win,4), "align", *np.round(stat["squared"], 3), flush=True)
    return results, arrays


def contrasts(x, y, src, labels, gallery):
    # Equal weight to each other same-class photo, all other-class photos, and each real query.
    groups = F.one_hot(gallery, int(gallery.max())+1).T.double()
    sums = (groups @ y.double())[labels]
    total = y.double().sum(0)
    k = groups.sum(1)[labels, None]
    own = y[src].double()
    other = (total-sums)/(len(y)-k)
    same = (sums-own)/(k-1)
    return torch.stack([(x.double()*(own-same)).sum(1), (x.double()*(same-other)).sum(1)], 1)


@torch.inference_mode()
def run(split, commit):
    data.setup()
    _, _, ql, gl, paths, classes, coverage = data.evaluate.load_split(CACHE, split)
    src = previous.original.match(paths, ql, gl)
    labels, gallery = ql.cuda(), gl.cuda()
    n = len(ql)
    features = load(paths["sketch"]+paths["photo"], split)
    z = features["layer08"]
    ref = contrasts(z[:n], z[n:], src, labels, gallery)
    fields = {"class_id": ql.numpy(), "source_id": src.cpu().numpy(), "gallery_class": gl.numpy(),
              "query_index": np.arange(n), "pc_share": features["pc_share"].cpu().numpy(), "reference": ref.cpu().numpy()}
    decomposition = {}
    for name in PROXIES:
        proxy = features[name]
        a, b = model.partial(z, proxy)
        coef = (z*proxy).sum(1)
        fields[name+"_coef"] = coef.cpu().numpy()
        terms = torch.stack([contrasts(x[:n], y[n:], src, labels, gallery) for x in (a,b) for y in (a,b)], 1)
        error = float((terms.sum(1)-ref).abs().max())
        assert error < 1e-6, error
        fields[name+"_terms"] = terms.cpu().numpy()
        decomposition[name] = dict(error=error, means=avg(terms))
        print("terms", name, np.round(avg(terms), 5), flush=True)
        features["without_"+name] = F.normalize(b, dim=1)
    results, singles = report(features, src, labels, gallery)
    fields.update(singles)
    out = data.OUT/f"origins-{split}.npz"
    np.savez_compressed(out, **fields)
    data.encode.write_json(out.with_suffix(".json"), dict(split=split, classes=classes, coverage=coverage,
        queries=n, photos=len(gl), seed=42, sources=sources(), results=results, terms=TERMS,
        singles=SINGLES, decomposition=decomposition, reference=avg(ref), label_diagnostic=True, commit=commit,
        device=torch.cuda.get_device_name(), branch=capture.BRANCH, npz_sha256=data.encode.sha(out)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=data.SPLITS)
    p.add_argument("commit")
    args = p.parse_args()
    run(args.split, args.commit)
