"""Select fusion on disjoint seen classes, then evaluate the locked arms."""

import argparse
import ast
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

import tf_sbir.text_visual_fusion as fusion
from experiments.text_visual_fusion import encode, protocol
from tf_sbir.metrics import evaluate_batch


ROOT = Path(__file__).resolve().parents[2]
HIST = ROOT / "docs/results/beta30-text-baseline-v1"
ATOM_BANK = ROOT / "baselines/text601_k8_sum/constants.pt"


def read(path):
    return json.loads(path.read_text())


def implementation():
    sources = [Path(__file__), Path(protocol.__file__), Path(encode.__file__),
               Path(fusion.__file__), ROOT / "tf_sbir/metrics.py",
               ROOT / "tf_sbir/cls_patch_selectivity.py"]
    return {str(p.relative_to(ROOT)): encode.sha(p) for p in sources}


def load_split(out, split):
    original = read(out / split / "rows.json")
    ready = read(out / split / "ready.json")
    assert encode.rows_digest(original) == ready["rows_sha256"]
    if split == "seen":
        assert ready["rows_sha256"] == protocol.SEEN_DIGEST
    historical = {r["split"]: r for r in read(HIST / "summary.json")["results"]}.get(split)
    groups = {}
    coverage = {}
    for role in ("sketch", "photo"):
        paths = [p for p in original if p.split("/")[1] == role]
        if historical:
            paths.sort()
            old_paths = ["/kaggle/working/clip-rank/" + p.split("/", 1)[0] + "/input/"
                         + p.split("/", 1)[1] for p in paths]
            coverage[role] = {"count": len(paths), "path_sha256": encode.rows_digest(old_paths)}
            assert coverage[role] == historical["coverage"][role]
        groups[role] = paths
    rows = groups["sketch"] + groups["photo"]
    positions = {p: i for i, p in enumerate(rows)}
    assert len(positions) == len(original)
    cache_signature = encode.sha(fusion.__file__) + encode.sha(encode.__file__)
    data = {k: torch.empty((len(rows), 512)) for k in ("native", "patch", "delivery")}
    filled = set()
    for n in range(ready["through_chunk"]):
        names = read(out / f"chunk-{n:04}.json")
        pairs = [(i, positions[name]) for i, name in enumerate(names) if name in positions]
        if not pairs:
            continue
        pack = torch.load(out / "features" / f"{n:04}.pt", weights_only=True, mmap=True)
        assert tuple(pack["signature"]) == (encode.rows_digest(names), cache_signature, fusion.CHECKPOINT_SHA)
        src, dst = zip(*pairs)
        assert filled.isdisjoint(dst)
        filled.update(dst)
        for k in data:
            data[k][list(dst)] = pack["fields"][k][list(src)]
    assert len(filled) == len(rows)
    categories = sorted({p.split("/")[2] for p in rows})
    labels = torch.tensor([categories.index(p.split("/")[2]) for p in rows])
    nq = len(groups["sketch"])
    q = {k: x[:nq].cuda() for k, x in data.items()}
    g = {k: x[nq:].cuda() for k, x in data.items()}
    return q, g, labels[:nq], labels[nq:], groups, categories, coverage


def reference_check(model, raw_q, text):
    path = HIST / "reference_query.py"
    fusion.check_file(path, protocol.REFERENCE_SHA)
    # Run the archived function as written, without importing its legacy filesystem bridge.
    function = next(n for n in ast.parse(path.read_bytes()).body
                    if isinstance(n, ast.FunctionDef) and n.name == "query")
    env = {"torch": torch, "normalize": F.normalize}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), "exec"), env)
    idx = torch.linspace(0, len(text)-1, 21, device=text.device).long()
    replay = env["query"](model, raw_q[idx], 8, 30.0)
    singleton = torch.cat([model.describe(x[None])[0] for x in raw_q[idx]])
    err = max((replay-text[idx]).abs().max().item(), (singleton-text[idx]).abs().max().item())
    assert err < 1e-6
    return err


def quantiles(x):
    at = torch.tensor([0., .25, .5, .75, 1.], device=x.device)
    return [float(a) for a in torch.quantile(x, at).cpu()]


class Embeddings:
    def __init__(self, queries, gallery, names):
        self.queries, self.gallery = queries, gallery
        model = fusion.TextQuery(ATOM_BANK)
        text, weight, remainder, offset = [], [], {}, {}
        for native in queries["native"].split(128):
            query, ids, w = model.describe(native)
            begin = len(text) * 128
            text.append(query)
            weight.append(w)
            basis = model.noun_basis(ids)
            alternate = model.noun_basis((ids + 301) % len(model.atoms)) if any("offset_nouns" in n for n in names) else None
            for view in queries:
                x = queries[view][begin:begin+len(native)]
                remainder.setdefault(view, []).append(fusion.visual_remainder(x, basis))
                if alternate is not None:
                    offset.setdefault(view, []).append(fusion.visual_remainder(x, alternate))
        self.text, self.weight = torch.cat(text), torch.cat(weight)
        self.remainder = {k: torch.cat(xs) for k, xs in remainder.items()}
        self.offset = {k: torch.cat(xs) for k, xs in offset.items()}
        self.api_error = reference_check(model, queries["native"], self.text)
        self.fusion_error = 0.

    def vectors(self, name, mean_weight=None):
        if name == "text":
            return self.text, self.gallery["native"]
        view, rule = name.split("--")
        qview, gview = fusion.VIEWS[view]
        plain, gallery = self.queries[qview], self.gallery[gview]
        if rule == "visual":
            return plain, gallery
        scramble = rule.startswith("scramble_")
        rule = rule.removeprefix("scramble_")
        visual = self.remainder[qview] if rule.startswith("remainder") else plain
        if rule == "offset_nouns":
            visual = self.offset[qview]
        if scramble:
            visual = visual.roll(79, dims=1)
        weights = {"fixed25": .25, "fixed50": .50, "fixed75": .75, "dispersion": self.weight,
                   "remainder50": .5, "remainder_dispersion": self.weight, "offset_nouns": self.weight,
                   "seen_mean": mean_weight, "remainder_seen_mean": mean_weight}
        w = weights[rule]
        q = fusion.fused_query(self.text, visual, w)
        g = fusion.fused_gallery(self.gallery["native"], gallery)
        w0 = torch.as_tensor(w, device=q.device).reshape(-1, 1)[:11]
        a = self.text[:11] @ self.gallery["native"][:31].T
        b = visual[:11] @ gallery[:31].T
        analytic = ((1-w0)*a + w0*b) / (2*((1-w0).square()+w0.square())).sqrt()
        self.fusion_error = max(self.fusion_error, (q[:11]@g[:31].T-analytic).abs().max().item())
        assert self.fusion_error < 2e-6
        return q, g


def batched_metrics(cosine, qlabels, glabels, map_k, p_k):
    # Same CPU topk on the same rescaled float32 scores as tf_sbir.metrics.evaluate_batch.
    score = ((cosine + 1.) * .5).clamp(min=torch.finfo(cosine.dtype).eps, max=1.)
    top = score.topk(map_k or len(glabels), dim=1, sorted=True).indices
    hits = glabels[top].eq(qlabels[:, None])
    ranks = torch.arange(1, top.shape[1]+1, dtype=torch.float32)
    ap = ((hits.cumsum(1) / ranks) * hits).sum(1) / hits.sum(1).clamp_min(1)
    near = score.topk(p_k, dim=1, sorted=True).indices
    prec = glabels[near].eq(qlabels[:, None]).float().mean(1)
    return torch.stack((ap, prec), 1)


def rank(q, g, qlabels, glabels, map_k, p_k, canonical):
    metrics, first = [], []
    err = 0.
    gt = g.T.contiguous()
    for lo in range(0, len(q), 64):
        sims = (q[lo:lo+64] @ gt).cpu()
        labels = qlabels[lo:lo+len(sims)]
        if canonical:
            vals = evaluate_batch(list(zip(sims, labels, strict=True)), glabels, map_k, p_k)
        else:
            vals = batched_metrics(sims, labels, glabels, map_k, p_k)
            # Verify one query in every block, including the start and end of each split.
            idx = len(sims)-1 if lo else 0
            ref = evaluate_batch([(sims[idx], labels[idx])], glabels, map_k, p_k)
            err = max(err, (ref[0]-vals[idx]).abs().max().item())
            assert err < 1e-6, (lo, err)
        metrics.append(vals)
        first.append(glabels[sims.argmax(1)].eq(labels))
    return torch.cat(metrics), torch.cat(first), err


def cluster_interval(delta, labels):
    # Resample entire classes and retain the query-weighted estimand of benchmark mAP.
    ids = np.unique(labels)
    counts = np.array([(labels == i).sum() for i in ids])
    sums = np.array([delta[labels == i].sum(dtype=np.float64) for i in ids])
    samples = np.random.default_rng(42).integers(0, len(ids), (5000, len(ids)))
    return (100*np.percentile(sums[samples].sum(1)/counts[samples].sum(1), [2.5, 97.5])).tolist()


@torch.inference_mode()
def run(out, split):
    started = time.monotonic()
    torch.set_num_threads(1)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dest = out / "evaluation"
    dest.mkdir(exist_ok=True)
    sources = implementation()
    lock_path = dest / "lock.json"
    lock = None if split == "seen" else read(lock_path)
    if lock:
        assert lock["sources"] == sources and lock["seen_rows"] == protocol.SEEN_DIGEST
        assert lock["seen_report_sha256"] == encode.sha(dest / "seen.json")
    names = lock["full_arms"] if lock else protocol.seen_arms()
    q, g, qlabels, glabels, rows, classes, coverage = load_split(out, split)
    features = Embeddings(q, g, names)
    map_k, p_k = (200, 200) if split == "sketchy_2" else (0, 100)
    summaries, arrays, first = {}, {}, {}
    metric_error = 0.
    for name in names:
        x, y = features.vectors(name, lock["seen_mean_visual_weight"] if lock else None)
        canonical = name == "text" or (lock and name == lock["primary"])
        m, hits, err = rank(x, y, qlabels, glabels, map_k, p_k, canonical)
        metric_error = max(metric_error, err)
        arrays[name], first[name] = m.numpy(), hits.numpy()
        base = arrays["text"]
        delta = arrays[name][:, 0]-base[:, 0]
        summaries[name] = {"mAP_pct": 100*m[:, 0].mean().item(),
                           "precision_pct": 100*m[:, 1].mean().item(),
                           "vs_text_pp": 100*delta.mean(dtype=np.float64),
                           "vs_text_class_ci95_pp": cluster_interval(delta, qlabels.numpy()),
                           "top1_fixes": int((first[name] & ~first["text"]).sum()),
                           "top1_losses": int((~first[name] & first["text"]).sum())}
        print(split, name, round(summaries[name]["mAP_pct"], 4), flush=True)
    npz = dest / f"{split}-queries.npz"
    np.savez_compressed(npz, **arrays, **{"top1_"+n:a for n,a in first.items()},
                        class_id=qlabels.numpy(), dispersion=features.weight.cpu().numpy())
    angles = {role: quantiles(torch.rad2deg(torch.acos((f["native"]*f["delivery"]).sum(1).clamp(-1, 1))))
              for role, f in (("sketch", q), ("photo", g))}
    hist_delta = None
    if lock:
        old = next(r for r in read(HIST / "summary.json")["results"] if r["split"] == split)
        hist_delta = [summaries["text"][k]-100*old[m] for k,m in (("mAP_pct","mAP"),("precision_pct","precision"))]
        assert max(map(abs, hist_delta)) < .03, (split, hist_delta)
    report = {"split":split, "map_k":map_k, "p_k":p_k, "queries":len(qlabels), "photos":len(glabels),
              "classes":classes, "coverage_against_historical":coverage, "metrics":summaries,
              "projection_angle_degrees_min_q25_median_q75_max":angles, "weight_quantiles":quantiles(features.weight),
              "reference_query_error":features.api_error, "direct_cosine_error":features.fusion_error,
              "reference_metric_error":metric_error, "historical_baseline_delta_pp":hist_delta,
              "sources":sources, "lock_sha256":encode.sha(lock_path) if lock else None,
              "query_records_sha256":encode.sha(npz), "torch":str(torch.__version__),
              "device":torch.cuda.get_device_name(), "seconds":time.monotonic()-started}
    path = dest / f"{split}.json"
    encode.write_json(path, report)
    if not lock:
        selection = protocol.select(summaries, features.weight.mean().item())
        selection.update({"sources":sources,"seen_rows":protocol.SEEN_DIGEST,"seen_report_sha256":encode.sha(path),
                          "selection":"max seen mAP, then seen P@100, then declared order; text eligible"})
        if lock_path.exists():
            assert read(lock_path) == selection, "A different lock already exists."
        else:
            encode.write_json(lock_path, selection)
        print("LOCK", selection["primary"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--split", choices=("seen",) + protocol.SPLITS, required=True)
    args = p.parse_args()
    run(args.out, args.split)
