"""Benchmark absolute sketch patch support within the frozen conditional text score."""
import json
from pathlib import Path
import sys
import time

import torch

from run_marginal import ARMS, Partition, evaluate_catalog, load_assets, reference, sha, summarize_metrics
from scope import match
from scope_condition import condition_on_sketch
from semantic_contour_audit import ANCHORS, CHECKPOINT, build_model, official_paths, parameter_digest
from sketch_ink_evidence import read_sketches


OUT = Path(__file__).resolve().parent
PRIOR = reference.P / 'scope-conditioned-photo-v1'
SUPPORT = {'stroke_support': 'stroke', 'uniform_support': 'uniform', 'rolled_support': 'rolled'}


def supported_query(query, support, assignments):
    coarse, detail, words = query
    weight = support / (coarse * support).sum(-1, keepdim=True)
    return coarse * weight, detail * weight.float(), words * weight[:, assignments].float()


def conditional_score(query, gallery):
    coarse, detail, words = query
    keys, photo_detail, photo_words = gallery['marginal']
    generic = (coarse - detail.double()) @ gallery['fixed'][0].T
    detailed = match(detail.double() @ keys.T, detail, photo_detail, words, photo_words)
    return generic + detailed


@torch.inference_mode()
def main(split):
    started = time.monotonic()
    catalog, bank, constants = load_assets()
    torch.backends.cudnn.allow_tf32 = False
    protocol = reference.protocol()
    config = json.loads((reference.B / 'config.json').read_text())
    data = reference.load_split(split)
    sketches, photos, labels, _, coverage = data
    official = official_paths(split, coverage)
    archived = json.loads((PRIOR / f'{split}.json').read_text())
    assert archived['coverage'] == coverage and archived['protocol'] == protocol
    partition = Partition(bank['assignments'], ANCHORS)

    checkpoint = torch.jit.load(str(CHECKPOINT), map_location='cpu')
    model = build_model(checkpoint.state_dict()).float().cuda().eval().requires_grad_(False)
    del checkpoint
    model_hash = config['clip_parameter_sha256']
    assert parameter_digest(model) == model_hash
    local, checks = read_sketches(official['sketch'], sketches, bank['source'][:ANCHORS], bank['photo_scale'], model)
    assert parameter_digest(model) == model_hash
    assert all(v.grad is None and not v.requires_grad for v in model.parameters())
    del model
    print('SKETCH_READOUT', split, len(sketches), checks, flush=True)
    offset = 0
    identities = {}

    def additional(query, gallery, scores):
        nonlocal offset
        fixed = query['fixed']
        count = len(fixed[0])
        end = offset + count
        conditional = condition_on_sketch(query, gallery, scores)['conditional']
        changed = {name: supported_query(fixed, local[kind][offset:end], partition.assignments)
                   for name, kind in SUPPORT.items()}
        if offset == 0:
            plain = supported_query(fixed, torch.ones_like(fixed[0]), partition.assignments)
            replay = max(float((base - now).abs().max()) for base, now in zip(fixed, plain))
            score_error = float((conditional - conditional_score(fixed, gallery)).abs().max())
            assert replay < 1e-12 and score_error < 2e-12
            identities.update(uniform_neutral=replay, explicit_pair=score_error)
        for coarse, detail, _ in changed.values():
            error = float((coarse.sum(-1) - 1).abs().max())
            identities['mass_conserved'] = max(error, identities.get('mass_conserved', 0.))
            assert error < 1e-12 and torch.all(detail.double() <= coarse + 1e-7)
        offset = end
        if offset % 2048 == 0 or offset == len(sketches):
            print('SCORED', split, offset, len(sketches), flush=True)
        return dict(conditional=conditional, **{k: conditional_score(v, gallery) for k, v in changed.items()})

    arms = {name: ARMS[name] for name in ('fixed', 'marginal_photo')}
    metrics, encoder_checks, (map_k, p_k), _ = evaluate_catalog(
        split, data, bank, constants, partition, arms, extra_scores=additional)
    assert offset == len(sketches)
    earlier = PRIOR / f'{split}-evidence.pt'
    assert sha(earlier) == archived['evidence_sha256']
    previous = torch.load(earlier, weights_only=True, map_location='cpu')
    assert previous['labels'].equal(labels)
    for name in (*arms, 'conditional'):
        assert all(a.equal(b) for a, b in zip(metrics[name], previous['metrics'][name])), name
    results = summarize_metrics(metrics, metrics['conditional'][0], previous['groups'])
    primary = results['stroke_support']['mAP']
    controls = ('conditional', 'uniform_support', 'rolled_support')
    differences = {name: primary - results[name]['mAP'] for name in controls}
    evidence = OUT / f'{split}-evidence.pt'
    torch.save(dict(metrics=metrics, labels=labels, groups=previous['groups']), evidence)
    summary = dict(split=split, full_benchmark=True, training=False, gradients=False, augmentation=False,
                   inductive_inference=True, ground_truth_used_for_scoring=False, prior_exact=True,
                   queries=len(sketches), gallery=len(photos), coverage=coverage, protocol=protocol,
                   model_sha256=model_hash, catalog_sha256=catalog['text_bank_sha256'],
                   prior_evidence_sha256=archived['evidence_sha256'], evidence_sha256=sha(evidence),
                   checks=dict(patch_reader=checks, posterior=encoder_checks, score=identities),
                   map_k=map_k, p_k=p_k, results=results, primary_differences=differences,
                   gate_passed=all(value > 0 for value in differences.values()),
                   seconds=time.monotonic() - started)
    target = OUT / f'{split}.json'
    temp = target.with_suffix('.json.tmp')
    temp.write_text(json.dumps(summary, indent=2))
    temp.replace(target)
    print('COMPLETE', split, json.dumps({k: v['mAP'] for k, v in results.items()}),
          'gate', summary['gate_passed'], flush=True)


if __name__ == '__main__':
    for split in sys.argv[1:]:
        main(split)
