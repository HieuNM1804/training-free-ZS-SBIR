"""Separate CLIP's native concept rankings from their probability calibration."""
from pathlib import Path
from types import SimpleNamespace
import hashlib
import json
import sys
import time

import torch
from torch.nn.functional import normalize

import reference_query as reference
from calibration import assign_weights_by_rank, entropy, entropy_matched_posterior
from competition import PhotoEvidence, sketch_logits
from score_metrics import score_metrics
from text_coverage import word_index_for_analysis

OUT = Path(__file__).resolve().parent
CHECKPOINT = Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt')
TOL = 1e-9


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stages(model, query, text, text_domain, text_common):
    visual = normalize(query.double(), dim=-1)
    native = visual @ text.T
    domain = normalize(visual - (visual @ model.domain) @ model.domain.T, dim=-1)
    common = normalize(domain - (domain @ model.common) @ model.common.T, dim=-1)
    return {'native': native, 'domain_projection': domain @ text_domain.T,
            'common_projection': common @ text_common.T, 'baseline': sketch_logits(model, query)}


@torch.inference_mode()
def run(split):
    start = time.monotonic()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    protocol = reference.protocol()
    config = json.loads((reference.B / 'config.json').read_text())
    for name in ('constants.pt', 'raw-text-bank.pt', 'words.json'):
        assert sha(reference.B / name) == config['assets'][name]
    weights = torch.load(reference.B / 'constants.pt', weights_only=True, map_location='cuda')
    model = SimpleNamespace(**{n: v.double() for n, v in weights.items() if not n.startswith('rotation_')})
    del weights
    bank = torch.load(reference.B / 'raw-text-bank.pt', weights_only=True, map_location='cuda')
    src = normalize(bank['source'].double(), dim=-1)
    src_domain = normalize(src - (src @ model.domain) @ model.domain.T, dim=-1)
    src_common = normalize(src_domain - (src_domain @ model.common) @ model.common.T, dim=-1)
    source_reconstruction = normalize((src_common @ model.input_basis) * model.input_scale, dim=-1)
    reconstruction_error = float((source_reconstruction - model.atoms).abs().max())
    assert reconstruction_error < 1e-5
    ckpt = torch.jit.load(str(CHECKPOINT), map_location='cpu')
    scale = float(ckpt.state_dict()['logit_scale'].double().exp())
    del ckpt
    assert abs(scale - 100) < 1e-3

    sketches, photos, labels, gallery_labels, coverage = reference.load_split(split)
    photo = PhotoEvidence.encode(photos, normalize(bank['target'].double(), dim=-1), scale)
    photo_prob = (photo.logits - photo.log_partition[:, None]).exp()
    evaluate = score_metrics()
    true_index = word_index_for_analysis(split, labels).cuda()
    evidence = {}
    true_ranks = {}
    calibrated_scales = []
    entropy_error = 0.0
    for lo in range(0, len(sketches), 32):
        hi = lo + 32
        logits = stages(model, sketches[lo:hi], src, src_domain, src_common)
        native = logits['native']
        base = logits['baseline'].softmax(-1)
        target = entropy(logits['baseline'])
        matched, accepted_scale = entropy_matched_posterior(native, target, scale)
        rank_only = assign_weights_by_rank(base, native)
        delta = float((entropy(native * accepted_scale[:, None]) - target).abs().max())
        entropy_error = max(entropy_error, delta)
        assert delta < TOL
        assert torch.equal(rank_only.sort(dim=-1).values, base.sort(dim=-1).values)
        calibrated_scales.append(accepted_scale.cpu())
        if lo == 0:
            one, one_scale = entropy_matched_posterior(native[:1], target[:1], scale)
            assert torch.allclose(matched[:1], one, rtol=0, atol=1e-12)
            assert torch.allclose(accepted_scale[:1], one_scale, rtol=0, atol=1e-10)

        conditions = {'reference_overlap': base, 'native_entropy_matched': matched,
                      'native_rank_only': rank_only, 'native_checkpoint_scale': (scale * native).softmax(-1)}
        for name, posterior in conditions.items():
            scores = (posterior @ photo_prob.T) / (4 * scale + 32)
            ap, p_at, map_k, p_k = evaluate(scores.cpu(), photos, labels[lo:hi], gallery_labels, split)
            evidence.setdefault(name, []).append((ap, p_at))

        truth = true_index[lo:hi]
        for name, value in logits.items():
            rank = (value > value.gather(1, truth.clamp_min(0)[:, None])).sum(1) + 1
            true_ranks.setdefault(name, []).append(torch.where(truth >= 0, rank, -1).cpu())
        if lo % 3072 == 0:
            print('EVALUATED', split, min(hi, len(sketches)), flush=True)

    earlier = torch.load(reference.P / 'photo-text-competition-v1' / f'{split}-evidence.pt', map_location='cpu', weights_only=True)
    base = earlier['metrics']['all_concepts_both_modalities']
    metrics = {name: tuple(torch.cat(tensors) for tensors in zip(*rows)) for name, rows in evidence.items()}
    assert torch.equal(metrics['reference_overlap'][0], base['ap'])
    assert torch.equal(metrics['reference_overlap'][1], base['precision'])
    true_ranks = {name: torch.cat(values) for name, values in true_ranks.items()}
    has_name = true_ranks['native'] > 0
    coverage_results = {}
    for name, rank in true_ranks.items():
        correct = rank[has_name].double()
        coverage_results[name] = dict(top1=float((correct == 1).double().mean()), top8=float((correct <= 8).double().mean()),
                                      mean_percentile=float(((601 - correct) / 600).mean()))
    cohorts = {'inside_reference_top8': has_name & (true_ranks['baseline'] <= 8),
               'outside_reference_top8': has_name & (true_ranks['baseline'] > 8), 'uncovered': ~has_name}
    results = {}
    for name, (ap, precision) in metrics.items():
        delta = ap - base['ap']
        results[name] = dict(mAP=float(ap.mean()), precision=float(precision.mean()), delta=float(delta.mean()),
                             cohorts={n: dict(count=int(mask.sum()), delta=float(delta[mask].mean())) for n, mask in cohorts.items()})
    calibrated_scales = torch.cat(calibrated_scales)
    assert calibrated_scales.isfinite().all()
    primary = results['native_entropy_matched']
    gate = (primary['delta'] > 0 and results['native_rank_only']['delta'] > 0
            and primary['cohorts']['outside_reference_top8']['delta'] > 0)
    path = OUT / f'{split}-evidence.pt'
    torch.save(dict(metrics=metrics, labels=labels, true_ranks=true_ranks, entropy_scales=calibrated_scales), path)
    scale_summary = dict(mean=float(calibrated_scales.mean()), min=float(calibrated_scales.min()), max=float(calibrated_scales.max()))
    report = dict(split=split, results=results, exact_name_coverage=coverage_results, entropy_scales=scale_summary,
                  source_reconstruction_error=reconstruction_error, max_entropy_error=entropy_error, gate_passed=gate,
                  queries=len(sketches), gallery=len(photos), coverage=coverage, protocol=protocol, map_k=map_k, p_k=p_k,
                  overlap_reference_exact=True, inductive_inference=True, evidence_sha256=sha(path),
                  full_benchmark=True, training=False, gradients=False, augmentation=False, seconds=time.monotonic() - start)
    (OUT / f'{split}.json').write_text(json.dumps(report, indent=2))
    print('COMPLETE', split, json.dumps(dict(results=results, exact_name_coverage=coverage_results, gate=gate)), flush=True)


if __name__ == '__main__':
    for arg in sys.argv[1:]:
        run(arg)
