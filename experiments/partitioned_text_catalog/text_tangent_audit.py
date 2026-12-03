"""Probe whether visual residuals contribute to the fixed lexical hard pairs."""
from pathlib import Path
import json
import re
import sys
import time

import torch
from torch.nn.functional import normalize

from run_marginal import (
    CATALOG, entropy, entropy_matched_posterior, load_assets, reference, sha, sketch_logits,
)
from text_tangent import TextTangent, verify


OUT = Path(__file__).resolve().parent
PRIOR = reference.P / 'fine-word-identity-v1'
ANCHORS = 601


def pair_inputs(split, labels, photo_labels, coverage):
    info = json.loads((PRIOR / f'{split}.json').read_text())
    path = PRIOR / f'{split}-evidence.pt'
    assert sha(path) == info['evidence_sha256'] and info['coverage'] == coverage
    evidence = torch.load(path, map_location='cpu', weights_only=True)
    assert evidence['labels'].equal(labels)
    trace = evidence['pair_records']
    pairs = trace['pairs'].long()
    assert pairs.shape == (len(labels), 2, 2)
    assert (photo_labels[pairs[:, :, 0]] == labels[:, None]).all()
    assert (photo_labels[pairs[:, :, 1]] != labels[:, None]).all()
    return pairs, trace['scores']['conditional'], trace['scores']['neutral_identity'], info['evidence_sha256']


def domain_shift(split, sketches, photos, labels, photo_labels, bank, words):
    def canonical(text):
        return re.sub('[^a-z0-9]', '', text.lower())

    reverse = {}
    for i, word in enumerate(words):
        reverse.setdefault(canonical(word), []).append(i)
    names = json.loads((reference.P / 'sketchy/classes.json').read_text())[split]
    ids = {i: reverse.get(canonical(name), []) for i, name in enumerate(names)}
    covered = {i: word[0] for i, word in ids.items() if len(word) == 1}
    assert len(covered) > 1
    image_shift = torch.stack([sketches[labels == i].mean(0) - photos[photo_labels == i].mean(0) for i in covered])
    word_ids = list(covered.values())
    text_shift = bank['source'][word_ids] - bank['target'][word_ids]
    image_mean, text_mean = image_shift.mean(0), text_shift.mean(0)
    centers = normalize(bank['source'][word_ids] + bank['target'][word_ids], dim=-1)
    visual = image_shift - image_mean
    lexical = text_shift - text_mean
    matrix = normalize(visual, dim=-1) @ normalize(lexical, dim=-1).T
    original_matrix = normalize(image_shift, dim=-1) @ normalize(text_shift, dim=-1).T
    mask = torch.eye(len(covered), device=matrix.device, dtype=torch.bool)
    detail = dict(covered_classes=len(covered), common_shift_cosine=float(normalize(image_mean, dim=0) @
                                                                       normalize(text_mean, dim=0)),
                  matched_cosine=float(matrix[mask].mean()), wrong_name_cosine=float(matrix[~mask].mean()),
                  matched_wins=int((matrix.diag() > matrix.masked_fill(mask, -torch.inf).amax(-1)).sum()),
                  original_matched_cosine=float(original_matrix[mask].mean()),
                  original_wrong_name_cosine=float(original_matrix[~mask].mean()),
                  native_center_projection_rms=float((visual * centers).sum(-1).square().mean().sqrt()))
    evidence = dict(class_ids=torch.tensor(list(covered)), word_ids=torch.tensor(word_ids),
                    centered_cosine=matrix.cpu(), original_cosine=original_matrix.cpu())
    return detail, evidence


def evaluate_pairs(labels, pair_scores, original, neutral, *, allow_empty=False):
    output = {}
    for i, name in enumerate(('hard', 'coarse_matched')):
        text = original[:, i]
        previous = text[:, 0] > text[:, 1]
        coarse = neutral[:, i]
        coarse_margin = coarse[:, 0] - coarse[:, 1]
        identity_margin = (text[:, 0] - text[:, 1]) - coarse_margin
        both_wrong = (~previous) & (coarse_margin <= 0) & (identity_margin <= 0)
        parts = {'all': torch.ones_like(previous), 'text_wrong': ~previous, 'both_terms_wrong': both_wrong}
        report = {}
        for cohort, mask in parts.items():
            query_classes = labels[mask].unique()
            if not len(query_classes):
                assert allow_empty, (name, cohort)
                report[cohort] = dict(count=0, classes=0, scores={})
                continue
            class_masks = [mask & (labels == cls) for cls in query_classes]
            rows = dict(count=int(mask.sum()), classes=len(query_classes), scores={})
            variants = {'conditional_text': text}
            for key, values in pair_scores.items():
                variants[key] = values[:, i]
                variants[f'text_with_{key}'] = text * (1 + values[:, i])
            for key, values in variants.items():
                margin = values[:, 0] - values[:, 1]
                win = margin > 0
                rows['scores'][key] = dict(query_win=float(win[mask].double().mean()),
                                           class_macro_win=float(torch.stack([win[m].double().mean()
                                                                             for m in class_masks]).mean()),
                                           positive=int((mask & win).sum()),
                                           ties=int((mask & (margin == 0)).sum()),
                                           repairs=int((mask & win & ~previous).sum()),
                                           harms=int((mask & ~win & previous).sum()),
                                           mean_margin=float(margin[mask].mean()))
            report[cohort] = rows
        output[name] = report
    return output


@torch.inference_mode()
def main(split):
    start = time.monotonic()
    protocol = reference.protocol()
    config, bank, model = load_assets()
    vocab_path = CATALOG / 'words20k.json'
    assert sha(vocab_path) == config['vocabulary_sha256']
    words = json.loads(vocab_path.read_text())
    sketches, photos, labels, photo_labels, coverage = reference.load_split(split)
    pairs, original, neutral, old_evidence = pair_inputs(split, labels, photo_labels, coverage)
    assert (original >= 0).all()
    q = normalize(sketches.double(), dim=-1)
    p = normalize(photos.double(), dim=-1)
    tangent = TextTangent.from_text(bank['source'][:ANCHORS], bank['target'][:ANCHORS])
    chunks = {}
    for lo in range(0, len(q), 256):
        hi = lo + 256
        indices = pairs[lo:hi].flatten(1).to(p.device)
        weights, _ = entropy_matched_posterior(q[lo:hi] @ tangent.source.T,
                                               entropy(sketch_logits(model, sketches[lo:hi])), bank['photo_scale'])
        if lo == 0:
            checks = verify(tangent, q[:5], p[indices[:5]], weights[:5])
        scores = tangent.scores(q[lo:hi], p[indices], weights)
        for name, values in scores.items():
            assert torch.isfinite(values).all() and (values.abs() <= 1 + 1e-12).all()
            chunks.setdefault(name, []).append(values.reshape(-1, 2, 2).cpu())
    visual = {name: torch.cat(rows) for name, rows in chunks.items()}
    separation, directions = domain_shift(split, q, p, labels, photo_labels, bank, words)
    outcomes = evaluate_pairs(labels, visual, original, neutral)
    hard = outcomes['hard']['all']['scores']
    gated = hard['text_with_transport']['class_macro_win']
    comparisons = {mode: gated - hard[mode]['class_macro_win']
                   for mode in ('conditional_text', 'text_with_raw', 'text_with_reverse_transport')}
    path = OUT / f'{split}-evidence.pt'
    torch.save(dict(labels=labels, pairs=pairs, text=original, coarse=neutral, visual=visual, directions=directions), path)
    result = dict(split=split, diagnostic_only=True, training=False, gradients=False, augmentation=False,
                  full_gallery_metrics=False, protocol=protocol, coverage=coverage, checks=checks,
                  pair_evidence_sha256=old_evidence, public_catalog_sha256=config['text_bank_sha256'],
                  domain_shift=separation, results=outcomes, primary_differences=comparisons,
                  gate_passed=all(v > 0 for v in comparisons.values()),
                  evidence_sha256=sha(path), seconds=time.monotonic() - start)
    temp = OUT / f'{split}.json.tmp'
    temp.write_text(json.dumps(result, indent=2))
    temp.replace(OUT / f'{split}.json')
    print('COMPLETE', split, json.dumps(dict(checks=checks, primary=comparisons, domain=separation)), flush=True)


if __name__ == '__main__':
    for split in sys.argv[1:]:
        main(split)
