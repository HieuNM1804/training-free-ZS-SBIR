"""Benchmark marginalization over generic versus detailed textual evidence."""
from pathlib import Path
from types import SimpleNamespace
import hashlib
import json
import sys
import time

import torch
from torch.nn.functional import normalize

import reference_query as reference
from calibration import entropy, entropy_matched_posterior
from competition import PhotoEvidence, sketch_logits
from partition import Partition
from scope import Scope, match
from score_metrics import score_metrics

OUT = Path(__file__).resolve().parent
CATALOG = reference.P / 'partitioned-text-catalog-v1'
NAMES = ('balanced_branch_prior', 'word_count_prior')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_match(scope, query, photo, q_logits, g_logits):
    detail_q, vector_q = scope.represent(query.float(), q_logits, True)
    detail_g, vector_g = scope.represent(photo.float(), g_logits, True)
    parent = query @ photo.T
    score = match(parent, detail_q, detail_g, vector_q, vector_g)
    expected = parent[0, 0].clone()
    for rows, children, count in scope.groups:
        local_q = q_logits[0, children].double()
        local_g = g_logits[0, children].double()
        log_mean = torch.log(torch.tensor(float(count), dtype=torch.double, device=rows.device))
        prob_q = (local_q.logsumexp(-1) - log_mean - q_logits[0, rows]).sigmoid()
        prob_g = (local_g.logsumexp(-1) - log_mean - g_logits[0, rows]).sigmoid()
        agreement = count * (local_q.softmax(-1) * local_g.softmax(-1)).sum(-1)
        expected += (query[0, rows] * photo[0, rows] * prob_q * prob_g * (agreement - 1)).sum()
    literal_error = float((score[0, 0] - expected).abs())
    no_detail = match(parent, torch.zeros_like(detail_q), detail_g, torch.zeros_like(vector_q), vector_g)
    assert torch.equal(parent, no_detail)
    neutral_logits = torch.zeros_like(q_logits[:1])
    dq, vq = scope.represent(query[:1].float(), neutral_logits, True)
    balanced_prior_error = 0.
    for indices, _, _ in scope.groups:
        balanced_prior_error = max(balanced_prior_error, float((dq[0, indices] - .5 * query[0, indices]).abs().max()))
    neutral_error = float((match(parent[:1], dq, detail_g, vq, vector_g) - parent[:1]).abs().max())
    single_error = max(float((dq1 - dq2[:1]).abs().max()) for dq1, dq2 in zip(scope.represent(query[:1].float(), q_logits[:1], True), (detail_q, vector_q)))
    assert max(literal_error, balanced_prior_error, neutral_error, single_error) < 1e-6
    return dict(explicit_latent_scope_error=literal_error, neutral_if_unspecified=True,
                neutral_if_uniform_child_error=neutral_error, balanced_prior_error=balanced_prior_error,
                singleton_error=single_error)


@torch.inference_mode()
def main(split):
    start = time.monotonic()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    official = reference.protocol()
    catalog = json.loads((CATALOG / 'construction.json').read_text())
    path = CATALOG / 'text_bank.pt'
    assert sha(path) == catalog['text_bank_sha256']
    bank = torch.load(path, weights_only=True, map_location='cuda')
    source_text, photo_text = bank['source'], bank['target']
    source32, photo32 = source_text.float(), photo_text.float()
    photo_scale = bank['photo_scale']
    partition = Partition(bank['assignments'], 601)
    scope = Scope(partition)
    config = json.loads((reference.B / 'config.json').read_text())
    path = reference.B / 'constants.pt'
    assert sha(path) == config['assets']['constants.pt']
    constants = torch.load(path, map_location='cuda', weights_only=True)
    model = SimpleNamespace(**{name: v.double() for name, v in constants.items() if not name.startswith('rotation_')})
    del constants

    sketches, photos, labels, photo_labels, coverage = reference.load_split(split)
    p = PhotoEvidence.encode(photos, photo_text[:601], photo_scale)
    photo_base = (p.logits - p.log_partition[:, None]).exp()
    unit_photos = normalize(photos.double(), dim=-1).float()
    shapes = ((len(photos), 601), (len(photos), len(photo_text)))
    photo_scope = {name: tuple(torch.empty(shape, device='cuda') for shape in shapes) for name in NAMES}
    photo_fixture = None
    for lo in range(0, len(photos), 192):
        hi = lo + 192
        child_logits = photo_scale * (unit_photos[lo:hi] @ photo32.T)
        child_logits[:, :601] = p.logits[lo:hi].float()
        if lo == 0:
            photo_fixture = child_logits[:13].clone()
        for name, buffers in photo_scope.items():
            detail, vector = scope.represent(photo_base[lo:hi].float(), child_logits, name == NAMES[0])
            buffers[0][lo:hi] = detail
            buffers[1][lo:hi] = vector
    del unit_photos, p

    old_result = json.loads((CATALOG / f'{split}.json').read_text())
    evidence_path = CATALOG / f'{split}-evidence.pt'
    assert sha(evidence_path) == old_result['evidence_sha256']
    previous = torch.load(evidence_path, map_location='cpu', weights_only=True)
    assert previous['labels'].equal(labels) and old_result['coverage'] == coverage
    evaluate = score_metrics()
    result_batches = {}
    query_detail = {name: [] for name in NAMES}
    photo_detail = {name: float(mass.sum(1).mean()) for name, (mass, _) in photo_scope.items()}
    safe_scale = 4 * int(partition.sizes.max()) + 32
    checks = {}
    for lo in range(0, len(sketches), 32):
        hi = lo + 32
        visual = normalize(sketches[lo:hi].double(), dim=-1)
        native = visual @ source_text[:601].T
        target = entropy(sketch_logits(model, sketches[lo:hi]))
        coarse, scale = entropy_matched_posterior(native, target, photo_scale)
        child_logits = scale[:, None].float() * (visual.float() @ source32.T)
        child_logits[:, :601] = (scale[:, None] * native).float()
        if lo == 0:
            checks = check_match(scope, coarse[:7], photo_base[:13], child_logits[:7], photo_fixture)
        parent = coarse @ photo_base.T
        scores = {'native601': parent / (4 * photo_scale + 32)}
        for name, (detail_g, vector_g) in photo_scope.items():
            detail, vector = scope.represent(coarse.float(), child_logits, name == NAMES[0])
            query_detail[name].append(detail.sum(1).cpu())
            scores[name] = match(parent, detail, detail_g, vector, vector_g) / safe_scale
        for name, score in scores.items():
            assert torch.isfinite(score).all() and float(score.abs().max()) < 1
            ap, precision, map_k, p_k = evaluate(score.cpu(), photos, labels[lo:hi], photo_labels, split)
            result_batches.setdefault(name, []).append((ap, precision))
        if lo % 3072 == 0:
            print('EVALUATED', split, min(hi, len(sketches)), flush=True)

    metrics = {name: tuple(torch.cat(r) for r in zip(*values)) for name, values in result_batches.items()}
    base, baseline_precision = previous['metrics']['native601']
    assert metrics['native601'][0].equal(base) and metrics['native601'][1].equal(baseline_precision)
    groups = previous['groups']
    results = {}
    for name, (ap, precision) in metrics.items():
        delta = ap - base
        cohorts = {}
        for i, label in enumerate(['original_name', 'expanded_name_only', 'not_exactly_named']):
            mask = groups == i
            cohorts[label] = dict(count=int(mask.sum()), delta=float(delta[mask].mean()) if mask.any() else None)
        results[name] = dict(mAP=float(ap.mean()), precision=float(precision.mean()), delta=float(delta.mean()), cohorts=cohorts)
    first = results[NAMES[0]]; previous_score = old_result['results']['partition_preserving_mass']
    gate = (first['mAP'] > max(results['native601']['mAP'], results[NAMES[1]]['mAP'], previous_score['mAP'])
            and first['cohorts']['expanded_name_only']['delta'] > 0
            and first['cohorts']['original_name']['delta'] > previous_score['cohorts']['original_name']['delta'])
    query_detail = {name: torch.cat(part) for name, part in query_detail.items()}
    evidence_file = OUT / f'{split}-evidence.pt'
    torch.save(dict(metrics=metrics, labels=labels, groups=groups, query_detail=query_detail), evidence_file)
    result = dict(split=split, results=results, earlier_catalog_mAP=previous_score['mAP'], gate_passed=gate,
                  mean_query_detail={name: float(v.mean()) for name, v in query_detail.items()}, mean_photo_detail=photo_detail,
                  checks=checks, training=False, gradients=False, inductive_inference=True, augmentation=False,
                  full_benchmark=True, queries=len(sketches), gallery=len(photos), protocol=official, coverage=coverage,
                  map_k=map_k, p_k=p_k, evidence_sha256=sha(evidence_file), seconds=time.monotonic() - start)
    (OUT / f'{split}.json').write_text(json.dumps(result, indent=2))
    print('COMPLETE', split, json.dumps(dict(results=results, mean_query_detail=result['mean_query_detail'], gate=gate)), flush=True)


if __name__ == '__main__':
    for split in sys.argv[1:]:
        main(split)
