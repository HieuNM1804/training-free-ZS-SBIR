"""Counterfactual availability of exact benchmark names, for diagnosis only."""
from pathlib import Path
import json
import re
import sys
import time

import torch
from torch.nn.functional import normalize

from run_marginal import (
    CATALOG, Partition, PhotoEvidence, Scope, check_marginal, entropy, entropy_matched_posterior,
    load_assets, match, reference, represent, score_metrics, sha, sketch_logits,
)
from native_clip import build_model


OUT = Path(__file__).resolve().parent
PRIOR = reference.P / 'scope-conditioned-photo-v1'
PAIRS = reference.P / 'fine-word-identity-v1'
CHECKPOINT = Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt')
ANCHORS = 601
ARMS = {
    'original': ('original', 'original'),
    'proxy_both': ('proxy', 'proxy'),
    'exact_sketch': ('exact', 'proxy'),
    'exact_photo': ('proxy', 'exact'),
    'exact_both': ('exact', 'exact'),
}


def canonical(name):
    return re.sub('[^a-z0-9]', '', name.lower())


def exact_text(names, config):
    sys.path.insert(0, str(CATALOG))
    from caption_encoder import CaptionEncoder, digest

    checkpoint = torch.jit.load(str(CHECKPOINT), map_location='cpu')
    model = build_model(checkpoint.state_dict()).float().cuda().eval().requires_grad_(False)
    del checkpoint
    assert digest(model) == config['clip_parameter_sha256']
    encoder = CaptionEncoder(model)
    source = normalize(encoder.encode([f'a sketch of a {name}.' for name in names]).cuda().double(), dim=-1)
    photo = normalize(encoder.encode([f'a photo of a {name}.' for name in names]).cuda().double(), dim=-1)
    assert digest(model) == config['clip_parameter_sha256']
    assert encoder.truncated == 0 and all(p.grad is None and not p.requires_grad for p in model.parameters())
    return source, photo


def missing_slots(words, names, bank, config):
    public = {canonical(word) for word in words}
    missing = {i: name for i, name in enumerate(names) if canonical(name) not in public}
    assert missing and len({canonical(name) for name in missing.values()}) == len(missing)
    exact = exact_text([name.replace('_', ' ') for name in missing.values()], config)
    original = bank['source'], bank['target']
    group = (exact[1] @ original[1][:ANCHORS].T).argmax(-1)
    assignment = bank['assignments']
    source_similarity = exact[0] @ original[0].T
    photo_similarity = exact[1] @ original[1].T
    similarity = source_similarity + photo_similarity
    is_child = torch.arange(len(assignment), device=assignment.device) >= ANCHORS
    allowed = (group[:, None] == assignment) & is_child
    proxy = torch.where(allowed.any(-1), similarity.masked_fill(~allowed, -torch.inf).argmax(-1), group)
    assert (assignment[proxy] == group).all()
    proxy_text = tuple(text[proxy] for text in original)
    metadata = {int(class_id): dict(name=name, anchor=int(group[i]), proxy=int(proxy[i]),
                                    anchor_word=words[int(group[i])], proxy_word=words[int(proxy[i])],
                                    sketch_text_cosine=float(source_similarity[i, proxy[i]]),
                                    photo_text_cosine=float(photo_similarity[i, proxy[i]]))
                for i, (class_id, name) in enumerate(missing.items())}
    return metadata, group, proxy, {'proxy': proxy_text, 'exact': exact}


def photo_gallery(photos, bank, partitions, scopes, added):
    scale = bank['photo_scale']
    p = PhotoEvidence.encode(photos, bank['target'][:ANCHORS], scale)
    photo_base = (p.logits - p.log_partition[:, None]).exp()
    gallery = {}
    for mode, partition in partitions.items():
        cols = len(partition.assignments)
        gallery[mode] = (torch.empty_like(photo_base), torch.empty_like(photo_base, dtype=torch.float),
                         torch.empty((len(photos), cols), device=photos.device, dtype=torch.float))
    unit_photos = normalize(photos.double(), dim=-1).float()
    public = bank['target'].float()
    additions = {mode: text[1].float() for mode, text in added.items()}
    checks = {}
    for lo in range(0, len(photos), 192):
        hi = lo + 192
        visual = unit_photos[lo:hi]
        raw = p.logits[lo:hi]
        words = scale * (visual @ public.T)
        words[:, :ANCHORS] = raw.float()
        for mode, buffers in gallery.items():
            logits = words if mode == 'original' else torch.cat((words, scale * (visual @ additions[mode].T)), -1)
            if lo == 0:
                checks[mode] = check_marginal(scopes[mode], partitions[mode], raw[:13], logits[:13])
            features = represent(scopes[mode], partitions[mode], photo_base[lo:hi], raw, logits, ('marginal',), None)
            for dst, feature in zip(buffers, features['marginal']):
                dst[lo:hi] = feature
    return photo_base, gallery, checks


def assess(split, data, bank, model, partitions, added):
    sketches, photos, labels, photo_labels, _ = data
    scopes = {mode: Scope(partition) for mode, partition in partitions.items()}
    photo_base, gallery, checks = photo_gallery(photos, bank, partitions, scopes, added)
    gallery_shifts = {name: representation[0] - photo_base for name, representation in gallery.items()}
    del photo_base
    fixed = bank['source']
    public = fixed.float()
    additions = {mode: text[0].float() for mode, text in added.items()}
    safe_scale = {mode: 4 * int(partition.sizes.max()) + 32 for mode, partition in partitions.items()}
    evaluate = score_metrics()
    batches = {name: [] for name in ARMS}
    for lo in range(0, len(sketches), 32):
        hi = lo + 32
        sample = sketches[lo:hi]
        visual = normalize(sample.double(), dim=-1)
        native = visual @ fixed[:ANCHORS].T
        target = entropy(sketch_logits(model, sample))
        coarse, scale = entropy_matched_posterior(native, target, bank['photo_scale'])
        scale32 = scale[:, None].float()
        words = scale32 * (visual.float() @ public.T)
        words[:, :ANCHORS] = (scale[:, None] * native).float()
        query = {}
        for mode, scope in scopes.items():
            extra = scale32 * (visual.float() @ additions[mode].T) if mode != 'original' else None
            logits = words if extra is None else torch.cat((words, extra), -1)
            query[mode] = scope.represent(coarse.float(), logits, True)
        for name, (source, photo) in ARMS.items():
            ds, vs = query[source]
            g, dp, vp = gallery[photo]
            masked = (coarse - ds.double()) @ gallery_shifts[photo].T
            score = (match(coarse @ g.T, ds, dp, vs, vp) - masked) / safe_scale[source]
            assert torch.isfinite(score).all() and float(score.abs().max()) < 1
            ap, precision, map_k, p_k = evaluate(score.cpu(), photos, labels[lo:hi], photo_labels, split)
            batches[name].append((ap, precision))
        if lo % 3072 == 0:
            print('EVALUATED', split, min(hi, len(sketches)), flush=True)
    metrics = {name: tuple(map(torch.cat, zip(*rows))) for name, rows in batches.items()}
    return metrics, checks, (map_k, p_k)


def read_evidence(root, split, coverage, labels):
    info = json.loads((root / f'{split}.json').read_text())
    path = root / f'{split}-evidence.pt'
    assert sha(path) == info['evidence_sha256'] and info['coverage'] == coverage
    evidence = torch.load(path, weights_only=True, map_location='cpu')
    assert evidence['labels'].equal(labels)
    return evidence, info['evidence_sha256']


def probe_support(data, bank, group, proxy, added, names, pair_records):
    sketches, photos, labels, photo_labels, _ = data
    positive, negative = pair_records['pairs'][:, 0].T
    assert photo_labels[positive].equal(labels) and (photo_labels[negative] != labels).all()
    base_scores = pair_records['scores']['conditional'][:, 0]
    failed = base_scores[:, 0] <= base_scores[:, 1]
    records = {}
    for i, class_id in enumerate(names):
        mask = labels == class_id
        sketch = normalize(sketches[mask].double(), dim=-1)
        exact_sketch = sketch @ added['exact'][0][i]
        proxy_sketch = sketch @ bank['source'][proxy[i]]
        in_group = bank['assignments'] == group[i]
        strongest = (sketch @ bank['source'][in_group].T).amax(-1)
        photo_delta = normalize(photos[positive[mask]].double(), dim=-1) - normalize(photos[negative[mask]].double(), dim=-1)
        records[class_id] = dict(sketch_exact_proxy=(exact_sketch - proxy_sketch).cpu(),
                                 sketch_exact_group=(exact_sketch - strongest).cpu(),
                                 photo_exact=(photo_delta @ added['exact'][1][i]).cpu(),
                                 photo_proxy=(photo_delta @ bank['target'][proxy[i]]).cpu(),
                                 failed=failed[mask])
    return records


def effects(metrics, mask):
    rows = {arm: dict(mAP=float(ap[mask].mean()), precision=float(pr[mask].mean()))
            for arm, (ap, pr) in metrics.items()}
    original, proxy, sketch, photo, both = (metrics[arm][0][mask].double() for arm in ARMS)
    changes = dict(proxy_vs_original=proxy - original, sketch_vs_proxy=sketch - proxy,
                   photo_vs_proxy=photo - proxy, both_vs_proxy=both - proxy, both_vs_original=both - original,
                   interaction=both - sketch - photo + proxy)
    return dict(queries=int(mask.sum()), results=rows,
                effects={name: float(value.mean()) for name, value in changes.items()})


def summarize_support(support):
    merged = {name: torch.cat([t[name] for t in support.values()]) for name in next(iter(support.values()))}
    cohorts = {'all': torch.ones_like(merged['failed']), 'original_misranked_pair': merged['failed']}
    return {cohort: dict(queries=int(mask.sum()), win={name: float((values[mask] > 0).double().mean())
                                                      for name, values in merged.items() if name != 'failed'})
            for cohort, mask in cohorts.items() if mask.any()}


@torch.inference_mode()
def main(split):
    start = time.monotonic()
    official = reference.protocol()
    catalog, bank, model = load_assets()
    word_path = CATALOG / 'words20k.json'
    assert sha(word_path) == catalog['vocabulary_sha256']
    words = json.loads(word_path.read_text())
    assert len(words) == len(bank['source']) == len(bank['target']) == 20000
    config = json.loads((reference.B / 'config.json').read_text())
    class_path = reference.P / 'sketchy/classes.json'
    classes = json.loads(class_path.read_text())[split]
    data = reference.load_split(split)
    sketches, photos, labels, _, coverage = data
    names, group, proxy, added = missing_slots(words, classes, bank, config)
    missing = torch.isin(labels, torch.tensor(list(names)))
    prior, prior_sha = read_evidence(PRIOR, split, coverage, labels)
    pairs, pairs_sha = read_evidence(PAIRS, split, coverage, labels)
    assert (prior['groups'][missing] == 2).all()
    support = probe_support(data, bank, group, proxy, added, names, pairs['pair_records'])
    partitions = {'original': Partition(bank['assignments'], ANCHORS)}
    extended = Partition(torch.cat((bank['assignments'], group)), ANCHORS)
    partitions.update(proxy=extended, exact=extended)
    print('MISSING', split, len(names), int(missing.sum()), flush=True)
    metrics, checks, (map_k, p_k) = assess(split, data, bank, model, partitions, added)
    assert all(a.equal(b) for a, b in zip(metrics['original'], prior['metrics']['conditional']))
    masks = {'all': torch.ones_like(missing), 'name_absent': missing, 'name_present': ~missing}
    original = metrics['original'][0].double()
    result = dict(split=split, diagnostic_only=True, eligible_for_zero_shot=False, used_unseen_class_names=True,
                  training=False, gradients=False, checkpoint_parameter_sha256=config['clip_parameter_sha256'],
                  source_catalog_sha256=catalog['text_bank_sha256'], class_names_sha256=sha(class_path),
                  query_count=len(sketches), gallery_count=len(photos), map_k=map_k, p_k=p_k,
                  protocol=official, coverage=coverage, original_per_query_exact=True,
                  prior_evidence_sha256=prior_sha, pair_evidence_sha256=pairs_sha, photo_checks=checks,
                  missing_query_fraction=float(missing.double().mean()),
                  missing_only_mAP_headroom=float(((1 - original) * missing).mean()),
                  cohorts={name: effects(metrics, mask) for name, mask in masks.items()},
                  missing_classes={i: {**meta, **effects(metrics, labels == i)} for i, meta in names.items()},
                  native_support=summarize_support(support))
    evidence_path = OUT / f'{split}-evidence.pt'
    torch.save(dict(metrics=metrics, labels=labels, missing=missing, support=support), evidence_path)
    result.update(evidence_sha256=sha(evidence_path), seconds=time.monotonic() - start)
    temporary = OUT / f'{split}.json.tmp'
    temporary.write_text(json.dumps(result, indent=2))
    temporary.replace(OUT / f'{split}.json')
    print('COMPLETE', split, json.dumps(result['cohorts']['all']), flush=True)


if __name__ == '__main__':
    for split in sys.argv[1:]:
        main(split)
