"""Compare fixed-channel inversion on both complete unseen Sketchy splits."""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import normalize

BASE = Path('/kaggle/working/clip-rank')
CACHE = BASE / 'sketchy'
OUT = BASE / 'head-contamination'
sys.path.insert(0, str(BASE))
from kd_eval import _retrieval_metrics
from prompt_invariant_choices import visual_populations
sys.path.insert(0, str(BASE/'internal-report-audit'))
from decode import reports
from head_contamination import integrated_evidence


def load(role, classes):
    parts = [torch.load(CACHE / f'tu-{role}-{h}.pt', weights_only=True) for h in range(4)]
    names = sum([x[0] for x in parts], [])
    order = sorted(range(len(names)), key=names.__getitem__)
    names = [names[i] for i in order]
    ids = [i for i, name in enumerate(names) if Path(name).parent.name in classes]
    features = torch.cat([x[1] for x in parts])[order][ids].cuda()
    flipped = torch.cat([x[2] for x in parts])[order][ids].float().cuda() if role == 'sketch' else None
    labels = torch.tensor([classes.index(Path(names[i]).parent.name) for i in ids])
    return features, flipped, labels, np.array(ids)


def official_rows(scores, labels, targets, split, unit, ordered_features):
    ranks = scores.topk(len(ordered_features), dim=1).indices.cpu()
    values = []
    for order, target in zip(ranks, targets, strict=True):
        ap, precision, _, _ = _retrieval_metrics(unit, ordered_features, target[None], labels[order], split)
        values.append(torch.stack((ap, precision)))
    return torch.stack(values).numpy()


@torch.inference_mode()
def main(split):
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.set_num_threads(1)
    start = time.monotonic()
    classes = json.loads((BASE / 'classes.json').read_text())[split]
    gallery, _, labels, gids = load('photo', classes)
    sketch, flipped, targets, qids = load('sketch', classes)
    expected = {'sketchy_1': (14179, 17100), 'sketchy_2': (12694, 12552)}
    assert (len(sketch), len(gallery)) == expected[split]
    drawing, photo = [torch.load(BASE / f'{name}.pt', weights_only=True).cuda() for name in ('drawing', 'photo')]
    observations = [(100 * (sketch @ bank.T)).softmax(1).double() / 2 +
                    (100 * (flipped @ bank.T)).softmax(1).double() / 2 for bank in (drawing, photo)]
    readings = [(100 * (gallery @ bank.T)).double().softmax(1) for bank in (drawing, photo)]
    folds = np.array([hashlib.sha256(f'42/gallery-image/{i}'.encode()).digest()[0] & 1 for i in gids])
    plans, diagnostics = [], []
    gallery_heads = reports('photo', gids)
    sketch_heads = reports('sketch', qids)
    for held in (0, 1):
        reference, columns = np.flatnonzero(folds != held), np.flatnonzero(folds == held)
        centers, member = visual_populations(gallery[reference], 128, np.random.SeedSequence([42, 128, held]))
        sizes = member.sum(1)
        prior = sizes / sizes.sum()
        channels = [(member @ reading[reference]) / sizes[:, None] for reading in readings]
        candidate = (32 * (normalize(gallery[columns].double(), dim=1) @ centers.T) + prior.log()).softmax(1)
        agreement = observations[0] @ channels[1].T
        methods = {'agreement': agreement / (agreement @ prior)[:, None]}
        head_channels = torch.einsum('zi,ihw->hzw', member, gallery_heads[reference]) / sizes[None,:,None]
        likelihood = torch.einsum('ihw,hzw->ihz', sketch_heads, head_channels).clamp_min(1e-30)
        ratio = likelihood.log() - (likelihood @ prior).log()[:,:,None]
        common = torch.einsum('ihw,zw->ihz', sketch_heads, channels[1]).clamp_min(1e-30)
        common_ratio = common.log() - (common @ prior).log()[:,:,None]
        for name, evidence in [('heads_product', likelihood.log().sum(1)),
                               ('heads_integrated', integrated_evidence(ratio)),
                               ('common_integrated', integrated_evidence(common_ratio))]:
            scaled = (evidence - evidence.max(1,keepdim=True).values).exp()
            methods[name] = scaled / (scaled @ prior)[:,None]
        plans.append((torch.tensor(columns, device='cuda'), candidate, methods))
        print('indexed fold', held, time.monotonic() - start, flush=True)
    cutoff = 200 if split == 'sketchy_2' else len(gallery)
    level = torch.linspace(.75, -.75, cutoff)
    ordered = torch.stack((level, (1 - level.square()).sqrt()), 1)
    unit = torch.tensor([[1., 0.]])
    results = {'semantic': []}
    for name in plans[0][2]:
        results[name] = []
    for first in range(0, len(sketch), 128):
        stop = min(first + 128, len(sketch))
        batch = slice(first, stop)
        native = observations[0][batch] @ readings[1].T
        results['semantic'].append(official_rows(native, labels, targets[batch], split, unit, ordered))
        for name in plans[0][2]:
            scores = torch.empty((stop - first, len(gallery)), device='cuda', dtype=torch.float64)
            for columns, candidate, methods in plans:
                scores[:, columns] = methods[name][batch] @ candidate.T
            results[name].append(official_rows(scores, labels, targets[batch], split, unit, ordered))
        if first % 1024 == 0:
            print('scored', stop, len(sketch), flush=True)
    values = {name: np.concatenate(chunks) for name, chunks in results.items()}
    assert all(x.shape == (len(sketch), 2) and np.isfinite(x).all() for x in values.values())
    np.savez_compressed(OUT / f'retrieval-rows-{split}.npz', query_ids=qids, **values)
    report = dict(split=split, queries=len(sketch), gallery=len(gallery), seed=42,
                  scores_percent={name: (value.mean(0, dtype=np.float64)*100).tolist() for name, value in values.items()},
                  diagnostics=diagnostics, elapsed_seconds=time.monotonic()-start)
    (OUT / f'retrieval-{split}.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report), flush=True)

if __name__ == '__main__':
    main(sys.argv[1])
