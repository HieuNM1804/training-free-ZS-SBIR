"""Privileged diagnostic of lexical grounding and instance-level contour agreement."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
import sys
import time

import torch
from torch.nn.functional import normalize, one_hot

from semantic_contour_audit import (
    ANCHORS, CHECKPOINT, Layout, build_model, entropy, entropy_matched_posterior, evaluate,
    evaluate_pairs, load_assets, official_paths, parameter_digest, photo_components, reference,
    sha, sketch_contours, sketch_logits,
)


OUT = Path(__file__).resolve().parent
PRIOR = reference.P / 'semantic-contour-v1'
SHAPE_READOUTS = ('contribution', 'absolute_contribution', 'shuffled', 'distance_only')


def exact_names(words, names):
    def key(s):
        return re.sub('[^a-z0-9]', '', s.lower())

    reverse = defaultdict(list)
    for index, word in enumerate(words):
        reverse[key(word)].append(index)
    candidates = [reverse[key(name)] for name in names]
    return torch.tensor([ids[0] if len(ids) == 1 else -1 for ids in candidates])


def sketchy_sources(paths, indices, labels, photo_labels, hard):
    gallery_paths = [Path(name) for name in paths['photo']]
    by_stem = defaultdict(list)
    for index, path in enumerate(gallery_paths):
        by_stem[path.parent.name, path.stem].append(index)
    by_class = {int(label): (photo_labels == label).nonzero().flatten().tolist() for label in labels.unique()}
    covered, pairs = [], []
    for row, query_id in enumerate(indices.tolist()):
        path = Path(paths['sketch'][query_id])
        matches = by_stem[path.parent.name, re.sub(r'-[0-9]+$', '', path.stem)]
        if len(matches) != 1:
            continue
        source = matches[0]
        label = int(labels[row])
        assert int(photo_labels[source]) == label
        near = next((index for index in hard[row, :, 0].tolist() if index != source), None)
        other = min((i for i in by_class[label] if i not in (source, near)),
                    key=lambda i: hashlib.sha256((str(path) + '|' + str(gallery_paths[i])).encode()).digest())
        covered.append(row)
        pairs.append(((source, near if near is not None else other), (source, other)))
    return torch.tensor(covered, dtype=torch.long), torch.tensor(pairs, dtype=torch.long).reshape(-1, 2, 2)


def contour_scores(layout, sketch, gallery, pairs, posterior, predicted, gold):
    measured = {}
    top_word = one_hot(predicted, ANCHORS).double()
    exact_word = one_hot(gold, ANCHORS).double()
    correct = predicted == gold
    assert top_word[correct].equal(exact_word[correct])
    symmetry_error = 0.
    for name, weights in (('full', posterior), ('top1', top_word), ('known', exact_word)):
        result, batch_error = evaluate(layout, sketch, gallery, pairs, weights)
        assert batch_error < 1e-10
        if name == 'full':
            measured['unguided'] = result['unguided']
        if name == 'known' and correct.any():
            # Independent CUDA index-add reductions can accumulate the same terms in a different order.
            same_rows = correct.cpu()
            symmetry_error = max(float((result[key][same_rows] - measured[f'top1_{key}'][same_rows])
                                       .abs().max()) for key in SHAPE_READOUTS)
            assert symmetry_error < 1e-12, symmetry_error
        measured.update({f'{name}_{key}': result[key] for key in SHAPE_READOUTS})
    return measured, symmetry_error


def source_metrics(scores, labels):
    report = {}
    for column, control in enumerate(('other_hard_relevant', 'other_same_class')):
        report[control] = {}
        for name, score in scores.items():
            margin = score[:, column, 0] - score[:, column, 1]
            won = margin > 0
            report[control][name] = dict(positive=int(won.sum()), ties=int((margin == 0).sum()),
                                         class_macro_win=float(torch.stack(
                                             [won[labels == label].double().mean() for label in labels.unique()]
                                         ).mean()))
    return report


def category_contrasts(scores, labels, text):
    report = {}
    comparisons = (
        ('known_global_word', 'top1_global_word'), ('known_local_word', 'top1_local_word'),
        ('known_contribution', 'top1_contribution'), ('known_contribution', 'known_shuffled'),
        ('known_contribution', 'known_distance_only'), ('known_absolute_contribution', 'unguided'),
    )
    classes = [labels == label for label in labels.unique()]
    draws = torch.randint(len(classes), (4096, len(classes)), generator=torch.Generator().manual_seed(20261204))
    for primary_name, control_name in comparisons:
        primary, control = scores[primary_name], scores[control_name]
        for suffix, a, b in (('direct', primary, control),
                              ('text', text * (1 + primary), text * (1 + control))):
            if primary_name.endswith('_word') and suffix == 'text':
                continue
            wins = (a[:, 0] > a[:, 1]).double() - (b[:, 0] > b[:, 1]).double()
            by_class = torch.stack([wins[mask].mean() for mask in classes])
            interval = torch.quantile(by_class[draws].mean(-1), by_class.new_tensor((.025, .975)))
            report[f'{primary_name}_minus_{control_name}_{suffix}'] = {
                'gain': float(by_class.mean()), 'class_bootstrap_95': interval.tolist(),
            }
    return report


@torch.inference_mode()
def main(split):
    started = time.monotonic()
    prior_report = json.loads((PRIOR / f'{split}.json').read_text())
    prior_file = PRIOR / f'{split}-evidence.pt'
    assert sha(prior_file) == prior_report['evidence_sha256']
    prior = torch.load(prior_file, map_location='cpu', weights_only=True)
    catalog, bank, constants = load_assets()
    torch.backends.cudnn.allow_tf32 = False
    config = json.loads((reference.B / 'config.json').read_text())
    sketches, photos, labels, photo_labels, coverage = reference.load_split(split)
    protocol = reference.protocol()
    assert coverage == prior_report['coverage'] and protocol == prior_report['protocol']
    assert config['clip_parameter_sha256'] == prior_report['model_sha256']
    assert catalog['text_bank_sha256'] == prior_report['catalog_sha256']
    assert labels[prior['index']].equal(prior['labels'])
    paths = official_paths(split, coverage)

    words_path = reference.B / 'words.json'
    assert sha(words_path) == config['assets']['words.json']
    words = json.loads(words_path.read_text())
    assert len(words) == ANCHORS
    names = json.loads((reference.P / 'sketchy/classes.json').read_text())[split]
    sample = prior['index']
    for query_id, label in zip(sample.tolist(), prior['labels'].tolist()):
        assert Path(paths['sketch'][query_id]).parent.name == names[label]
    truth = exact_names(words, names)[prior['labels']]
    covered = truth >= 0
    indices, gold, gold_labels = sample[covered], truth[covered].cuda(), prior['labels'][covered]
    original, coarse = prior['text'][covered], prior['coarse'][covered]
    pairs = prior['pairs'][covered]
    assert (photo_labels[pairs[:, :, 0]] == gold_labels[:, None]).all()
    assert (photo_labels[pairs[:, :, 1]] != gold_labels[:, None]).all()
    if split != 'tuberlin':
        source_rows, source = sketchy_sources(paths, indices, gold_labels, photo_labels, pairs)
    else:
        source_rows, source = torch.empty(0, dtype=torch.long), torch.empty((0, 2, 2), dtype=torch.long)
    joined = torch.cat((pairs, source))
    photo_ids, lookup = joined.unique(return_inverse=True, sorted=True)
    base_pairs, source_pairs = lookup[:len(pairs)], lookup[len(pairs):]
    q, p = sketches[indices], photos[photo_ids]
    posterior, _ = entropy_matched_posterior(normalize(q.double(), dim=-1) @ bank['source'][:ANCHORS].T,
                                            entropy(sketch_logits(constants, q)), bank['photo_scale'])
    predicted = posterior.argmax(-1)
    checkpoint = torch.jit.load(str(CHECKPOINT), map_location='cpu')
    model = build_model(checkpoint.state_dict()).float().cuda().eval().requires_grad_(False)
    del checkpoint
    assert parameter_digest(model) == prior_report['model_sha256']
    layout = Layout.grid(q.device)
    sketch = sketch_contours([paths['sketch'][i] for i in indices.tolist()], layout)
    gallery, encoder = photo_components([paths['photo'][i] for i in photo_ids.tolist()], p,
                                        bank['target'][:ANCHORS], bank['photo_scale'], layout, model)
    assert parameter_digest(model) == prior_report['model_sha256']
    assert all(v.grad is None and not v.requires_grad for v in model.parameters())
    scores, symmetry = contour_scores(layout, sketch[:2], gallery, base_pairs, posterior, predicted, gold)
    expected = {*SHAPE_READOUTS, 'unguided'}
    replay = max(float((scores[key if key == 'unguided' else f'full_{key}']
                        - prior['visual'][key][covered]).abs().max()) for key in expected)
    assert replay < 5e-6, replay
    photo_prob = (bank['photo_scale'] * (normalize(p.double(), dim=-1) @ bank['target'][:ANCHORS].T)).softmax(-1).cpu()
    local_prob = gallery['contribution'].transpose(1, 2)
    for name, ids in (('known', gold.cpu()), ('top1', predicted.cpu())):
        query_word = ids[:, None, None]
        scores[f'{name}_global_word'] = photo_prob[base_pairs, query_word]
        scores[f'{name}_local_word'] = local_prob[base_pairs, query_word].amax(-1)

    correct = (predicted == gold).cpu()
    cohorts = {'covered': torch.ones_like(correct), 'native_wrong': ~correct, 'native_correct': correct}
    results = {
        name: evaluate_pairs(gold_labels[mask], {key: val[mask] for key, val in scores.items()},
                             original[mask], coarse[mask], allow_empty=True)
        for name, mask in cohorts.items()
    }
    wrong = cohorts['native_wrong']
    contrasts = category_contrasts({key: val[wrong, 0] for key, val in scores.items()},
                                   gold_labels[wrong], original[wrong, 0])
    instance, instance_symmetry = {}, 0.
    instance_scores = {}
    if len(source):
        instance_scores, instance_symmetry = contour_scores(
            layout, (sketch[0][source_rows], sketch[1][source_rows]), gallery, source_pairs,
            posterior[source_rows], predicted[source_rows], gold[source_rows],
        )
        instance_scores['raw_cosine'] = (normalize(q[source_rows].double(), dim=-1)[:, None, None]
                                         * normalize(p.double(), dim=-1)[source_pairs]).sum(-1).cpu()
        instance = source_metrics(instance_scores, gold_labels[source_rows])

    evidence = OUT / f'{split}-evidence.pt'
    torch.save(dict(indices=indices, labels=gold_labels, gold=gold.cpu(), prediction=predicted.cpu(),
                    pairs=pairs, text=original, coarse=coarse, scores=scores, source_rows=source_rows,
                    source_pairs=source, source_scores=instance_scores), evidence)
    output = dict(split=split, diagnostic_only=True, ground_truth_name_used=True, full_gallery_metrics=False,
                  training=False, gradients=False, augmentation=False, coverage=coverage, protocol=protocol,
                  model_sha256=prior_report['model_sha256'], catalog_sha256=prior_report['catalog_sha256'],
                  prior_evidence_sha256=prior_report['evidence_sha256'], evidence_sha256=sha(evidence),
                  sample_count=len(sample), covered_count=len(indices), top1_correct=int(correct.sum()),
                  source_photo_count=len(source), unique_source_photos=len(source[:, 0, 0].unique()),
                  source_control_fallback_count=int((source[:, 0, 1] == source[:, 1, 1]).sum()),
                  replay_error=replay, identical_word_max_error=max(symmetry, instance_symmetry),
                  encoder=encoder, contour=sketch[2], category=results,
                  wrong_hard_pair_contrasts=contrasts, same_category_instance=instance,
                  seconds=time.monotonic() - started)
    target = OUT / f'{split}.json'
    temp = target.with_suffix('.json.tmp')
    temp.write_text(json.dumps(output, indent=2))
    temp.replace(target)
    print('COMPLETE', split, 'coverage', len(indices), 'native_correct', int(correct.sum()),
          'instances', len(source), 'replay', replay, flush=True)


if __name__ == '__main__':
    for split in sys.argv[1:]:
        main(split)
