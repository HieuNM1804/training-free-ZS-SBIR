"""Separate changes in word ordering from changes in the distribution of confidence."""
import json
from pathlib import Path
import sys
import time

import torch

from calibration import assign_weights_by_rank
from run_marginal import ARMS, Partition, Scope, evaluate_catalog, load_assets, reference, sha, summarize_metrics
from run_stroke_supported_scope import conditional_score, supported_query
from scope_condition import condition_on_sketch
from semantic_contour_audit import ANCHORS, CHECKPOINT, build_model, official_paths, parameter_digest
from sketch_ink_evidence import read_sketches


OUT = Path(__file__).resolve().parent
PRIOR = reference.P / 'stroke-supported-scope-v1'


def separate(native, patched):
    return (assign_weights_by_rank(native, patched),
            assign_weights_by_rank(patched, native))


@torch.inference_mode()
def main(split):
    start = time.monotonic()
    prior_report = json.loads((PRIOR / f'{split}.json').read_text())
    catalog, bank, constants = load_assets()
    torch.backends.cudnn.allow_tf32 = False
    protocol = reference.protocol()
    data = reference.load_split(split)
    sketches, photos, labels, _, coverage = data
    paths = official_paths(split, coverage)
    assert prior_report['protocol'] == protocol and prior_report['coverage'] == coverage
    assert catalog['text_bank_sha256'] == prior_report['catalog_sha256']
    model_hash = json.loads((reference.B / 'config.json').read_text())['clip_parameter_sha256']
    assert model_hash == prior_report['model_sha256']

    checkpoint = torch.jit.load(str(CHECKPOINT), map_location='cpu')
    model = build_model(checkpoint.state_dict()).float().cuda().eval().requires_grad_(False)
    del checkpoint
    assert parameter_digest(model) == model_hash
    patch, checks = read_sketches(paths['sketch'], sketches, bank['source'][:ANCHORS], bank['photo_scale'], model)
    assert parameter_digest(model) == model_hash
    assert all(value.grad is None and not value.requires_grad for value in model.parameters())
    del model
    print('SKETCH_READOUT', split, len(sketches), checks, flush=True)
    partition = Partition(bank['assignments'], ANCHORS)
    scope = Scope(partition)
    entropy_rows = []
    offset = 0
    identity_error = 0.

    def factorial(query, gallery, words, scores):
        nonlocal offset, identity_error
        original = query['fixed']
        native = original[0]
        stop = offset + len(native)
        patched = supported_query(original, patch['stroke'][offset:stop], partition.assignments)
        baseline = condition_on_sketch(query, gallery, scores)['conditional']
        rank_only, mass_only = separate(native, patched[0])
        rank_controls = {
            'uniform_rank': assign_weights_by_rank(native, native * patch['uniform'][offset:stop]),
            'rolled_rank': assign_weights_by_rank(native, native * patch['rolled'][offset:stop]),
        }
        native_sorted = native.sort(-1).values
        patch_sorted = patched[0].sort(-1).values
        assert all(posterior.sort(-1).values.equal(native_sorted) for posterior in (rank_only, *rank_controls.values()))
        assert mass_only.sort(-1).values.equal(patch_sorted)
        for reference_pdf, outcome in ((patched[0], rank_only), (native, mass_only)):
            order = reference_pdf.argsort(dim=-1, descending=True, stable=True)
            sorted_outcome = outcome.gather(1, order)
            assert (sorted_outcome[:, 1:] <= sorted_outcome[:, :-1]).all()
        paired_posteriors = torch.stack((native, patched[0]))
        entropy = -torch.special.xlogy(paired_posteriors, paired_posteriors).sum(-1)
        entropy_rows.append(entropy.T.cpu())
        if offset == 0:
            neutral = (native, *scope.represent(native.float(), words, True))
            identity_error = max(float((a - b).abs().max()) for a, b in zip(neutral, original))
            assert identity_error < 1e-12
        offset = stop
        if offset % 2048 == 0 or offset == len(sketches):
            print('SCORED', split, offset, len(sketches), flush=True)
        controlled = {'rank_only': rank_only, 'spectrum_only': mass_only, **rank_controls}
        return dict(conditional=baseline, stroke_support=conditional_score(patched, gallery),
                    **{name: conditional_score((p, *scope.represent(p.float(), words, True)), gallery)
                       for name, p in controlled.items()})

    arms = {k: ARMS[k] for k in ('fixed', 'marginal_photo')}
    metrics, cfg, (map_k, p_k), _ = evaluate_catalog(
        split, data, bank, constants, partition, arms, query_scores=factorial)
    assert offset == len(sketches)
    prior_file = PRIOR / f'{split}-evidence.pt'
    assert sha(prior_file) == prior_report['evidence_sha256']
    stored = torch.load(prior_file, map_location='cpu', weights_only=True)
    assert stored['labels'].equal(labels)
    for name in (*arms, 'conditional', 'stroke_support'):
        assert all(a.equal(b) for a, b in zip(metrics[name], stored['metrics'][name])), name
    entropy = torch.cat(entropy_rows)
    delta = entropy[:, 1] - entropy[:, 0]
    confidence = dict(native_entropy_mean=float(entropy[:, 0].mean()), supported_entropy_mean=float(entropy[:, 1].mean()),
                      mean_entropy_delta=float(delta.mean()), sharpened_count=int((delta < 0).sum()),
                      entropy_delta_quartiles=torch.quantile(delta, delta.new_tensor((.25, .5, .75))).tolist())
    results = summarize_metrics(metrics, metrics['conditional'][0], stored['groups'])
    output = OUT / f'{split}-evidence.pt'
    torch.save(dict(metrics=metrics, labels=labels, groups=stored['groups'], entropy=entropy), output)
    report = dict(split=split, full_benchmark=True, diagnostic_factorial=True, inductive_inference=True, training=False,
                  gradients=False, augmentation=False, ground_truth_used_for_scoring=False, coverage=coverage,
                  protocol=protocol, queries=len(sketches), gallery=len(photos), map_k=map_k, p_k=p_k,
                  model_sha256=model_hash, catalog_sha256=catalog['text_bank_sha256'], evidence_sha256=sha(output),
                  prior_evidence_sha256=prior_report['evidence_sha256'], references_exact=True,
                  checks=dict(encoder=checks, posterior=cfg, conditional_reconstruction_error=identity_error,
                              exact_probability_spectra=True, preserved_orders_verified=True),
                  results=results, confidence=confidence, seconds=time.monotonic() - start)
    final = OUT / f'{split}.json'
    temp = final.with_suffix('.json.tmp')
    temp.write_text(json.dumps(report, indent=2))
    temp.replace(final)
    print('COMPLETE', split, json.dumps({k: v['mAP'] for k, v in results.items()}), confidence, flush=True)


if __name__ == '__main__':
    for split in sys.argv[1:]:
        main(split)
