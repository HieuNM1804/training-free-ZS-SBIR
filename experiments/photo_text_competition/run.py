"""Full KD-SBIR evaluation of photo-side concept competition and matched controls."""
from pathlib import Path
from types import SimpleNamespace
import hashlib
import json
import sys
import time

import torch
from torch.nn.functional import cosine_similarity, normalize

import reference_query as reference
from competition import PhotoEvidence, score_block, sketch_logits
from diagnostics import per_query_metrics
from score_metrics import score_metrics

OUT = Path(__file__).resolve().parent
CHECKPOINT = Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt')
PRIMARY = 'all_concept_normalization'
WITHIN = 'selected_concept_normalization'
JOINT = 'unnormalized_mixture'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def replay_scores(photos, text, scale, source, photo_evidence):
    indices, scores, mass = score_block(source, photo_evidence)
    identity = float((scores[PRIMARY] - (scores[WITHIN] + mass)).abs().max())
    probabilities = photo_evidence.logits.softmax(dim=-1)
    weights = source.gather(1, indices).softmax(dim=-1)
    expected = torch.einsum('qi,qig->qg', weights, probabilities.T[indices])
    overlap_error = float((scores[PRIMARY].exp() - expected).abs().max())
    _, single, _ = score_block(source[:1], PhotoEvidence.encode(photos[-1:], text, scale))
    _, reversed_scores, _ = score_block(source.flip(0), PhotoEvidence.encode(photos.flip(0), text, scale))
    singleton_error = max(float((value[0, -1] - single[name][0, 0]).abs()) for name, value in scores.items())
    order_error = max(float((value - reversed_scores[name].flip((0, 1))).abs().max()) for name, value in scores.items())
    assert max(identity, overlap_error, singleton_error, order_error) < 1e-10
    return dict(partition_identity=identity, probability_overlap=overlap_error,
                singleton=singleton_error, order=order_error)


def forced_errors(baseline, prefix_scores, relevance, score_rows, support_mass, margin):
    """Pair selection uses labels exclusively after all inductive scores are fixed."""
    positive = baseline.masked_fill(~relevance, -torch.inf).argmax(1)
    rows = torch.arange(len(baseline), device=baseline.device)
    dominates = (prefix_scores > prefix_scores[rows, positive][:, None] + margin).all(dim=-1)
    blockers = dominates & ~relevance
    forced = blockers.any(1)
    negative = baseline.masked_fill(~blockers, -torch.inf).argmax(1)
    margins = {name: (values[rows, positive] - values[rows, negative])[forced].cpu() for name, values in score_rows.items()}
    outside = (support_mass[rows, positive] - support_mass[rows, negative])[forced].cpu()
    assert torch.all(baseline[rows, positive][forced] < baseline[rows, negative][forced])
    assert torch.allclose(margins[PRIMARY], margins[WITHIN] + outside, atol=1e-12, rtol=1e-12)
    return forced.cpu(), positive[forced].cpu(), negative[forced].cpu(), margins, outside


@torch.inference_mode()
def main(split):
    start = time.monotonic()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    protocol = reference.protocol()
    config = json.loads((reference.B / 'config.json').read_text())
    for name in ('constants.pt', 'raw-text-bank.pt', 'words.json'):
        assert sha(reference.B / name) == config['assets'][name]
    constants = torch.load(reference.B / 'constants.pt', map_location='cuda', weights_only=True)
    model = SimpleNamespace(**{n: t.double() for n, t in constants.items() if not n.startswith('rotation_')})
    del constants
    assert model.atoms.shape == model.target.shape == (601, 512)
    text_bank = torch.load(reference.B / 'raw-text-bank.pt', weights_only=True, map_location='cuda')
    text = normalize(text_bank['target'].double(), dim=-1)
    assert text.shape == model.target.shape
    ckpt = torch.jit.load(str(CHECKPOINT), map_location='cpu')
    scale_tensor = ckpt.state_dict()['logit_scale']
    scale = float(scale_tensor.double().exp())
    del ckpt
    assert abs(scale - 100) < 1e-3

    sketches, photos, labels, photo_labels, coverage = reference.load_split(split)
    targets = normalize(photos.double(), dim=-1)
    photo_evidence = PhotoEvidence.encode(photos, text, scale)
    anchors = ((model.target @ model.output_basis) * model.output_scale) @ model.output_basis.T
    anchor_scores = targets @ anchors.T
    native_query = reference.query(model, sketches, 8, 30.0)
    native_metric = per_query_metrics()
    evaluate = score_metrics()
    native_ap, native_precision, map_k, p_k = native_metric(native_query, photos, labels, photo_labels, split)
    expected = json.loads((reference.P / 'beta30-text-baseline-v1' / f'{split}.json').read_text())
    assert expected['coverage'] == coverage and expected['protocol'] == protocol
    assert expected['mAP'] == float(native_ap.mean()) and expected['precision'] == float(native_precision.mean())
    cosines = torch.stack([cosine_similarity(q[None], photos, dim=-1).cpu() for q in native_query[:17]])
    verify_ap, verify_pr, _, _ = evaluate(cosines, photos, labels[:17], photo_labels, split)
    assert torch.equal(verify_ap, native_ap[:17]) and torch.equal(verify_pr, native_precision[:17])
    checks = replay_scores(photos[:39], text, scale, sketch_logits(model, sketches[:11]),
                           PhotoEvidence.encode(photos[:39], text, scale))
    print('BASELINE AND REPLAY', split, float(native_ap.mean()), checks, flush=True)

    labels_gpu = labels.cuda()
    photo_labels_gpu = photo_labels.cuda()
    collected = {}
    diagnostic = []
    positions = torch.arange(1, 9, device='cuda', dtype=torch.double)
    strict_gap = 1e-5 * float(anchors.norm(dim=-1).max())
    for lo in range(0, len(sketches), 32):
        hi = lo + 32
        source = sketch_logits(model, sketches[lo:hi])
        indices, score_rows, support_mass = score_block(source, photo_evidence)
        baseline_rows = native_query[lo:hi].double() @ targets.T
        prefix = anchor_scores.T[indices].transpose(1, 2).cumsum(-1) / positions
        relevance = labels_gpu[lo:hi, None].eq(photo_labels_gpu)
        row = forced_errors(baseline_rows, prefix, relevance, score_rows, support_mass, strict_gap)
        diagnostic.append(row)
        for name, scores in score_rows.items():
            # Positive, pair-independent affine map to the KD-SBIR cosine input interval.
            cosine_scale = scores / (4 * scale + 32)
            assert torch.isfinite(cosine_scale).all() and float(cosine_scale.abs().max()) < 1
            ap, precision, cutoff, pr_k = evaluate(cosine_scale.cpu(), photos, labels[lo:hi], photo_labels, split)
            assert (cutoff, pr_k) == (map_k, p_k)
            collected.setdefault(name, []).append((ap, precision))
        if lo % 2048 == 0:
            print('EVALUATED', split, min(hi, len(sketches)), len(sketches), flush=True)

    results = {'baseline': dict(mAP=float(native_ap.mean()), precision=float(native_precision.mean()))}
    evidence = {'baseline': dict(ap=native_ap, precision=native_precision)}
    for name, chunks in collected.items():
        ap = torch.cat([chunk[0] for chunk in chunks])
        precision = torch.cat([chunk[1] for chunk in chunks])
        evidence[name] = dict(ap=ap, precision=precision)
        results[name] = dict(mAP=float(ap.mean()), precision=float(precision.mean()), delta=float((ap - native_ap).mean()))

    forced = torch.cat([row[0] for row in diagnostic])
    margins = {name: torch.cat([row[3][name] for row in diagnostic]) for name in collected}
    outside = torch.cat([row[4] for row in diagnostic])
    corpus = {name: dict(corrected=int((margin > 1e-9).sum()), rate=float((margin > 1e-9).double().mean()),
                         tie_count=int((margin.abs() <= 1e-9).sum())) for name, margin in margins.items()}
    pair_summary = dict(
        cohort='Best baseline relevant photo versus highest ranked irrelevant photo strictly ahead under every monotone text mixture',
        pairs=int(forced.sum()), fraction=float(forced.double().mean()), results=corpus,
        mean_full_bank_support_mass_margin=float(outside.mean()),
        outside_of_support_repairs=int(((margins[WITHIN] <= 1e-9) & (margins[PRIMARY] > 1e-9)).sum()),
        outside_of_support_harms=int(((margins[WITHIN] > 1e-9) & (margins[PRIMARY] <= 1e-9)).sum()),
        mechanism_delta_full_vs_within=float((evidence[PRIMARY]['ap'] - evidence[WITHIN]['ap']).mean()),
    )
    evidence_file = OUT / f'{split}-evidence.pt'
    torch.save(dict(metrics=evidence, labels=labels, forced=forced, margins=margins, support_mass=outside,
                    positive=torch.cat([row[1] for row in diagnostic]), negative=torch.cat([row[2] for row in diagnostic])), evidence_file)
    result = dict(split=split, queries=len(sketches), gallery=len(photos), results=results, mechanism=pair_summary,
                  coverage=coverage, protocol=protocol, map_k=map_k, p_k=p_k, beta=30, k=8, photo_scale=scale,
                  checks=checks, evidence_sha256=sha(evidence_file), training=False, gradients=False, augmentation=False,
                  inductive_inference=True, full_benchmark=True, official_metric_body=True,
                  selected_primary=PRIMARY, parameter_sweep=False, seconds=time.monotonic() - start)
    (OUT / f'{split}.json').write_text(json.dumps(result, indent=2))
    print('COMPLETE', split, json.dumps(dict(results=results, mechanism=pair_summary)), flush=True)


if __name__ == '__main__':
    for split in sys.argv[1:]:
        main(split)
