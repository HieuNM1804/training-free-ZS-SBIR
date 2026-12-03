"""Evaluate vocabulary expansion while preserving the original concept masses."""
from pathlib import Path
from types import SimpleNamespace
import hashlib
import json
import re
import sys
import time

import torch
from torch.nn.functional import normalize

import reference_query as reference
from calibration import entropy, entropy_matched_posterior
from competition import PhotoEvidence, sketch_logits
from partition import Partition
from score_metrics import score_metrics

OUT = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def names_for_analysis(split, words, labels):
    def canonical(name):
        return re.sub('[^a-z0-9]', '', name.lower())

    word_ids = {}
    for i, word in enumerate(words):
        word_ids.setdefault(canonical(word), []).append(i)
    classes = json.loads((reference.P / 'sketchy/classes.json').read_text())[split]
    groups = []
    for name in classes:
        matches = word_ids.get(canonical(name), [])
        if any(m < 601 for m in matches):
            groups.append(0)
        elif len(matches) == 1:
            groups.append(1)
        else:
            groups.append(2)
    return torch.tensor(groups)[labels]


def check_partition(partition, source, photo, source_value, photo_value):
    query = partition.represent(source, source_value)
    gallery = partition.represent(photo, photo_value)
    direct = torch.tensor(0., device=source.device, dtype=torch.double)
    for indices, members, count in partition.groups:
        left = source_value[0, members].double().softmax(-1)
        right = photo_value[0, members].double().softmax(-1)
        local = (left * right).sum(-1) * count
        direct += (source[0, indices].double() * photo[0, indices].double() * local).sum()
    shown = float((query[0].double() @ gallery[0].double() - direct).abs())
    neutral = partition.represent(source[:1], torch.zeros_like(source_value[:1]))
    neutral_error = float((neutral[0].double() @ gallery.double().T - source[0].double() @ photo.double().T).abs().max())
    singleton = float((query[:1] - partition.represent(source[:1], source_value[:1])).abs().max())
    reconstructed = max(partition.check_marginal(source, query), partition.check_marginal(photo, gallery))
    assert max(shown, neutral_error, singleton, reconstructed) < 2e-6
    return dict(conditional_score_error=shown, neutral_condition_error=neutral_error,
                singleton_error=singleton, anchor_marginal_error=reconstructed)


@torch.inference_mode()
def main(split):
    start = time.monotonic()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    official = reference.protocol()
    construction = json.loads((OUT / 'construction.json').read_text())
    bank_path = OUT / 'text_bank.pt'
    assert sha(bank_path) == construction['text_bank_sha256']
    words = json.loads((OUT / 'words20k.json').read_text())
    assert sha(OUT / 'words20k.json') == construction['vocabulary_sha256']
    bank = torch.load(bank_path, weights_only=True, map_location='cuda')
    source_text, photo_text = bank['source'], bank['target']
    scale = bank['photo_scale']
    partition = Partition(bank['assignments'], 601)
    source_text_float = source_text.float()
    photo_text_float = photo_text.float()
    constants_path = reference.B / 'constants.pt'
    config = json.loads((reference.B / 'config.json').read_text())
    assert sha(constants_path) == config['assets']['constants.pt']
    constants = torch.load(constants_path, map_location='cuda', weights_only=True)
    model = SimpleNamespace(**{n: v.double() for n, v in constants.items() if not n.startswith('rotation_')})
    del constants

    sketches, gallery, labels, gallery_labels, coverage = reference.load_split(split)
    photo = PhotoEvidence.encode(gallery, photo_text[:601], scale)
    coarse_gallery = (photo.logits - photo.log_partition[:, None]).exp()
    dimension = len(words)
    refined_gallery = torch.empty((len(gallery), dimension), device='cuda')
    flat_gallery = torch.empty_like(refined_gallery)
    photo_norm = normalize(gallery.double(), dim=-1).float()
    photo_fixture = None
    for lo in range(0, len(gallery), 192):
        hi = lo + 192
        logits = scale * (photo_norm[lo:hi] @ photo_text_float.T)
        logits[:, :601] = photo.logits[lo:hi].float()
        refined_gallery[lo:hi] = partition.represent(coarse_gallery[lo:hi].float(), logits)
        flat_gallery[lo:hi] = logits.softmax(-1)
        if lo == 0:
            photo_fixture = logits[:13].clone()
    del photo, photo_norm
    print('PHOTO FEATURES', split, len(gallery), flush=True)

    evaluate = score_metrics()
    previous = torch.load(reference.P / 'native-text-calibration-v1' / f'{split}-evidence.pt', map_location='cpu', weights_only=True)
    reference_ap, reference_pr = previous['metrics']['native_entropy_matched']
    result_rows = {}
    checks = {}
    safe_score_scale = 4 * int(partition.sizes.max()) + 32
    for lo in range(0, len(sketches), 32):
        hi = lo + 32
        visual = normalize(sketches[lo:hi].double(), dim=-1)
        coarse_logits = visual @ source_text[:601].T
        prior_entropy = entropy(sketch_logits(model, sketches[lo:hi]))
        coarse, calibrated_scale = entropy_matched_posterior(coarse_logits, prior_entropy, scale)
        child_logits = calibrated_scale[:, None].float() * (visual.float() @ source_text_float.T)
        child_logits[:, :601] = (calibrated_scale[:, None] * coarse_logits).float()
        refined = partition.represent(coarse.float(), child_logits)
        if lo == 0:
            checks = check_partition(partition, coarse[:7].float(), coarse_gallery[:13].float(), child_logits[:7], photo_fixture)
        scores = {
            'native601': (coarse @ coarse_gallery.T) / (4 * scale + 32),
            'partition_preserving_mass': (refined @ refined_gallery.T).double() / safe_score_scale,
            'flat_expansion': (child_logits.softmax(-1) @ flat_gallery.T).double() / safe_score_scale,
        }
        for name, value in scores.items():
            assert torch.isfinite(value).all() and float(value.abs().max()) < 1
            ap, pr, map_k, p_k = evaluate(value.cpu(), gallery, labels[lo:hi], gallery_labels, split)
            result_rows.setdefault(name, []).append((ap, pr))
        if lo % 3072 == 0:
            print('EVALUATED', split, min(hi, len(sketches)), flush=True)

    metrics = {name: tuple(torch.cat(t) for t in zip(*values)) for name, values in result_rows.items()}
    assert torch.equal(metrics['native601'][0], reference_ap) and torch.equal(metrics['native601'][1], reference_pr)
    groups = names_for_analysis(split, words, labels)
    results = {}
    for name, (ap, pr) in metrics.items():
        delta = ap - reference_ap
        cohort = {}
        for i, key in enumerate(('original_name', 'expanded_name_only', 'not_exactly_named')):
            mask = groups == i
            cohort[key] = dict(count=int(mask.sum()), delta=float(delta[mask].mean()) if mask.any() else None)
        results[name] = dict(mAP=float(ap.mean()), precision=float(pr.mean()), delta=float(delta.mean()), cohorts=cohort)
    primary = results['partition_preserving_mass']; flat = results['flat_expansion']
    new_name = primary['cohorts']['expanded_name_only']
    gate = (primary['delta'] > 0 and primary['mAP'] > flat['mAP'] and new_name['count'] > 0 and new_name['delta'] > 0)
    evidence_path = OUT / f'{split}-evidence.pt'
    torch.save(dict(metrics=metrics, labels=labels, groups=groups), evidence_path)
    report = dict(split=split, results=results, checks=checks, gate_passed=gate, words=len(words), anchor_size=601,
                  text_source_sha256=construction['text_bank_sha256'], inductive=True, full_benchmark=True,
                  training=False, gradients=False, augmentation=False, baseline_replay_exact=True,
                  evidence_sha256=sha(evidence_path), coverage=coverage, official=official, queries=len(sketches), gallery=len(gallery),
                  map_k=map_k, p_k=p_k, seconds=time.monotonic() - start)
    (OUT / f'{split}.json').write_text(json.dumps(report, indent=2))
    print('COMPLETE', split, json.dumps(dict(results=results, gate=gate)), flush=True)


if __name__ == '__main__':
    for split in sys.argv[1:]:
        main(split)
