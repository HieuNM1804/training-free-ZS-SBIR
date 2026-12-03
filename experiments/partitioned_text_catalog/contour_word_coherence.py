"""Check whether separate sketch concepts are mistakenly joined into one contour."""
import json
from pathlib import Path
import sys
import time

import torch
from torch.nn.functional import normalize, one_hot

from semantic_contour import agreement, relative_to_unguided
from semantic_contour_audit import (
    ANCHORS, CHECKPOINT, Layout, build_model, entropy, entropy_matched_posterior, evaluate_pairs,
    load_assets, official_paths, parameter_digest, photo_components, reference, sha, sketch_contours,
    sketch_logits,
)


OUT = Path(__file__).resolve().parent
PRIOR = reference.P / 'semantic-contour-v1'
CONTROLS = ('conditional_text', 'text_with_pooled', 'text_with_endpoint_marginal',
            'text_with_shared_rolled', 'text_with_photo_only')


def outer(values):
    return values[..., :, None] * values[..., None, :]


def semantic_joint(probability, query):
    weighted = probability * query[:, None, :]
    pooled = outer(weighted.sum(-1))
    same_under_pool = weighted @ weighted.transpose(-2, -1)
    shared = weighted @ probability.transpose(-2, -1)
    return pooled, same_under_pool, shared


def check_joint(probability, query, energy):
    pooled, matched, shared = semantic_joint(probability, query)
    one = one_hot(query.argmax(-1), query.shape[-1]).double()
    only_pooled, only_matched, only_shared = semantic_joint(probability, one)
    explicit = (outer(probability[0].T) * query[0, :, None, None]).sum(0)
    photo_joint = outer(energy) * shared
    total = photo_joint.sum((1, 2), keepdim=True)
    endpoint = photo_joint.sum(-1, keepdim=True)
    divisor = torch.where(total > 0, total, 1.)
    independent = (endpoint @ endpoint.transpose(-2, -1)) / divisor
    endpoint_error = (independent.sum(-1, keepdim=True) - endpoint) / divisor
    errors = dict(explicit=float((shared[0] - explicit).abs().max()),
                  one_label=max(float((only_pooled - only_shared).abs().max()),
                                float((only_pooled - only_matched).abs().max())),
                  mixture_cross_term=float((matched - pooled).clamp_min(0).abs().max()),
                  endpoint_marginal=float(endpoint_error.abs().max()))
    assert max(errors.values()) < 1e-10, errors
    return errors


def evaluate(layout, sketch, gallery, pair_indices, posterior):
    q_indices = torch.arange(len(pair_indices)).repeat_interleave(4)
    p_indices = pair_indices.flatten()
    summaries, mixed_parts = {}, []
    for start in range(0, len(p_indices), 64):
        q, p = q_indices[start:start + 64], p_indices[start:start + 64]
        energy = gallery['mass'][p].cuda()
        probability = gallery['contribution'][p].cuda().double()
        weights = posterior[q]
        if start == 0:
            checks = check_joint(probability[:6], weights[:6], energy[:6])
        pooled, matched, shared = semantic_joint(probability, weights)
        mass = outer(energy)
        photo_joint = shared * mass
        endpoints = photo_joint.sum(-1)
        joint = dict(pooled=pooled * mass, same_under_pool=matched * mass, shared=photo_joint,
                     endpoint_marginal=outer(endpoints),
                     shared_rolled=shared.roll((16, 16), (1, 2)) * mass,
                     photo_only=(probability @ probability.transpose(-2, -1)) * mass)
        relation = layout.relations(gallery['axial'][p].cuda())
        base = agreement(sketch[0][q], gallery['flat'][p].cuda())
        radial_base = agreement(sketch[1][q], gallery['flat_radius'][p].cuda())
        mixed = joint['pooled'][:, layout.left, layout.right]
        same = joint['same_under_pool'][:, layout.left, layout.right]
        total = mixed.sum(-1)
        mixed_parts.append(((mixed - same).sum(-1) / torch.where(total > 0, total, 1.)).cpu())
        for name, together in joint.items():
            detail, radial = layout.pair_descriptor(together[:, layout.left, layout.right], relation)
            values = {
                name: relative_to_unguided(agreement(sketch[0][q], detail), base),
                name + '_distance': relative_to_unguided(agreement(sketch[1][q], radial), radial_base),
            }
            for key, value in values.items():
                assert torch.isfinite(value).all() and (value.abs() <= 1 + 1e-12).all()
                summaries.setdefault(key, []).append(value.cpu())
    fraction = torch.cat(mixed_parts).reshape(-1, 2, 2)
    assert (fraction >= -1e-12).all() and (fraction <= 1 + 1e-12).all()
    return {key: torch.cat(rows).reshape(-1, 2, 2) for key, rows in summaries.items()}, fraction, checks


@torch.inference_mode()
def main(split):
    started = time.monotonic()
    earlier = json.loads((PRIOR / f'{split}.json').read_text())
    earlier_file = PRIOR / f'{split}-evidence.pt'
    assert sha(earlier_file) == earlier['evidence_sha256']
    prior = torch.load(earlier_file, map_location='cpu', weights_only=True)
    catalog, bank, constants = load_assets()
    torch.backends.cudnn.allow_tf32 = False
    config = json.loads((reference.B / 'config.json').read_text())
    sketches, photos, labels, photo_labels, coverage = reference.load_split(split)
    protocol = reference.protocol()
    assert coverage == earlier['coverage'] and protocol == earlier['protocol']
    assert config['clip_parameter_sha256'] == earlier['model_sha256']
    assert catalog['text_bank_sha256'] == earlier['catalog_sha256']
    paths = official_paths(split, coverage)
    index, pairs = prior['index'], prior['pairs']
    gold, text, coarse = prior['labels'], prior['text'], prior['coarse']
    assert labels[index].equal(gold)
    assert (photo_labels[pairs[:, :, 0]] == gold[:, None]).all()
    assert (photo_labels[pairs[:, :, 1]] != gold[:, None]).all()
    photo_ids, lookup = pairs.unique(return_inverse=True, sorted=True)
    q, p = sketches[index], photos[photo_ids]
    posterior, _ = entropy_matched_posterior(normalize(q.double(), dim=-1) @ bank['source'][:ANCHORS].T,
                                            entropy(sketch_logits(constants, q)), bank['photo_scale'])
    checkpoint = torch.jit.load(str(CHECKPOINT), map_location='cpu')
    model = build_model(checkpoint.state_dict()).float().cuda().eval().requires_grad_(False)
    del checkpoint
    assert parameter_digest(model) == earlier['model_sha256']
    layout = Layout.grid(q.device)
    sketch = sketch_contours([paths['sketch'][i] for i in index.tolist()], layout)
    gallery, encoder = photo_components([paths['photo'][i] for i in photo_ids.tolist()], p,
                                        bank['target'][:ANCHORS], bank['photo_scale'], layout, model)
    assert parameter_digest(model) == earlier['model_sha256']
    assert all(v.grad is None and not v.requires_grad for v in model.parameters())
    scores, cross_word, identities = evaluate(layout, sketch[:2], gallery, lookup, posterior)
    prior_geometry = prior['visual']
    replay = max(float((scores['pooled'] - prior_geometry['contribution']).abs().max()),
                 float((scores['pooled_distance'] - prior_geometry['distance_only']).abs().max()))
    assert replay < 5e-6, replay
    results = evaluate_pairs(gold, scores, text, coarse)
    primary = results['hard']['all']['scores']
    differences = {name: primary['text_with_shared']['class_macro_win'] - primary[name]['class_macro_win']
                   for name in CONTROLS}
    coverage_fraction = cross_word[:, 0]
    cross_summary = dict(mean=float(coverage_fraction.mean()),
                         quartiles=torch.quantile(coverage_fraction.flatten(),
                                                 coverage_fraction.new_tensor((.25, .5, .75))).tolist())

    evidence = OUT / f'{split}-evidence.pt'
    torch.save(dict(index=index, labels=gold, pairs=pairs, text=text, coarse=coarse, visual=scores,
                    cross_word=cross_word), evidence)
    report = dict(split=split, diagnostic_only=True, full_gallery_metrics=False, ground_truth_name_used=False,
                  training=False, gradients=False, augmentation=False, coverage=coverage, protocol=protocol,
                  model_sha256=earlier['model_sha256'], catalog_sha256=earlier['catalog_sha256'],
                  prior_evidence_sha256=earlier['evidence_sha256'], evidence_sha256=sha(evidence),
                  sample_queries=len(index), unique_pair_photos=len(photo_ids), replay_error=replay,
                  checks=dict(encoder=encoder, contour=sketch[2], joint=identities), results=results,
                  cross_word_mass=cross_summary, primary_differences=differences,
                  gate_passed=all(value > 0 for value in differences.values()),
                  seconds=time.monotonic() - started)
    target = OUT / f'{split}.json'
    temp = target.with_suffix('.json.tmp')
    temp.write_text(json.dumps(report, indent=2))
    temp.replace(target)
    print('COMPLETE', split, 'replay', replay, 'differences', json.dumps(differences), flush=True)


if __name__ == '__main__':
    for split in sys.argv[1:]:
        main(split)
