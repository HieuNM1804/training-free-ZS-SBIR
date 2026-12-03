"""Evaluate a fixed alternative-concept model and a vocabulary-tail information control."""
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
from competition import PhotoEvidence, sketch_logits
from likelihood import mismatch_coupling, score_probabilities, uniform_tail_posterior
from score_metrics import score_metrics

OUT = Path(__file__).resolve().parent
CHECKPOINT = Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt')
EPS = 1e-10


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_score_invariance(sketch, photo, kernel, shuffled):
    result = score_probabilities(sketch, photo, photo @ kernel.T, photo @ shuffled.T)
    positive = result['overlap']
    explicit = (sketch[1, :, None] * kernel * photo[2, None, :]).sum()
    log_ratio = positive[1, 2].log() - explicit.log()
    error = float((result['matched_mismatch'][1, 2] - log_ratio).abs())
    uniform_model = (torch.ones_like(kernel) - torch.eye(len(kernel), device=kernel.device)) / (len(kernel) - 1)
    uniform = sketch @ (photo @ uniform_model.T).T
    uniform_error = float((uniform - ((1 - positive) / (len(kernel) - 1))).abs().max())
    perm_photo = photo.flip(0)
    reverse = score_probabilities(sketch.flip(0), perm_photo, perm_photo @ kernel.T, perm_photo @ shuffled.T)
    order_error = max(float((v - reverse[n].flip((0, 1))).abs().max()) for n, v in result.items())
    individual = score_probabilities(sketch[1:2], photo[2:3], photo[2:3] @ kernel.T, photo[2:3] @ shuffled.T)
    single_error = max(float((v[1, 2] - individual[n][0, 0]).abs()) for n, v in result.items())
    assert max(error, uniform_error, order_error, single_error) < 1e-11
    return dict(direct_contraction=error, uniform_null_identity=uniform_error, order=order_error, singleton=single_error)


def word_index_for_analysis(split, labels):
    words = json.loads((reference.B / 'words.json').read_text())
    classes = json.loads((reference.P / 'sketchy/classes.json').read_text())[split]

    def normalized(word):
        return re.sub('[^a-z0-9]', '', word.lower())

    public = {}
    for index, word in enumerate(words):
        public.setdefault(normalized(word), []).append(index)
    indices = [public.get(normalized(label), []) for label in classes]
    return torch.tensor([row[0] if len(row) == 1 else -1 for row in indices])[labels]


@torch.inference_mode()
def main(split):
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
    ckpt = torch.jit.load(str(CHECKPOINT), map_location='cpu')
    scale = float(ckpt.state_dict()['logit_scale'].double().exp())
    del ckpt
    assert abs(scale - 100) < 1e-3
    kernel, construction = mismatch_coupling(bank['source'], bank['target'], scale)
    permutation = torch.randperm(len(kernel), generator=torch.Generator().manual_seed(137)).cuda()
    scrambled = kernel[permutation][:, permutation]
    sketches, photos, labels, gallery_labels, coverage = reference.load_split(split)
    photo_evidence = PhotoEvidence.encode(photos, normalize(bank['target'].double(), dim=-1), scale)
    probabilities = (photo_evidence.logits - photo_evidence.log_partition[:, None]).exp()
    alternatives = probabilities @ kernel.T
    scrambled_alternatives = probabilities @ scrambled.T
    evaluate = score_metrics()
    checks = check_score_invariance(sketch_logits(model, sketches[:11]).softmax(-1), probabilities[:79], kernel, scrambled)
    print('CHECKS', split, checks, construction, flush=True)
    ids_label = word_index_for_analysis(split, labels)
    labels_cuda = labels.cuda()
    gallery_labels_cuda = gallery_labels.cuda()
    metrics, margins = {}, {}
    stored = dict(tail_mass=[], truth_in_top=[], truth_rank=[], truth_covered=[])
    for lo in range(0, len(sketches), 32):
        hi = lo + 32
        logits = sketch_logits(model, sketches[lo:hi])
        posterior = logits.softmax(-1)
        ids = logits.topk(8, dim=-1).indices
        scores = score_probabilities(posterior, probabilities, alternatives, scrambled_alternatives)
        uniform_tail = uniform_tail_posterior(posterior, ids)
        assert torch.allclose(uniform_tail.sum(1), posterior.sum(1), atol=1e-12, rtol=0)
        scores['uniform_tail'] = uniform_tail @ probabilities.T

        # Metadata, labels, and hard pairs are used only after deployable scores are computed.
        word = ids_label[lo:hi].cuda()
        known = word >= 0
        stored['truth_covered'].append(known.cpu())
        stored['truth_in_top'].append(((ids == word[:, None]).any(1) & known).cpu())
        stored['tail_mass'].append((1 - posterior.gather(1, ids).sum(1)).cpu())
        true_logit = logits.gather(1, word.clamp_min(0)[:, None])
        stored['truth_rank'].append(torch.where(known, 1 + (logits > true_logit).sum(1), -1).cpu())
        relevant = labels_cuda[lo:hi, None].eq(gallery_labels_cuda)
        good = scores['overlap'].masked_fill(~relevant, -torch.inf).argmax(1)
        bad = scores['overlap'].masked_fill(relevant, -torch.inf).argmax(1)
        rows = torch.arange(len(logits), device='cuda')
        for name, value in scores.items():
            # Same affine adapter as the full-vocabulary reference.
            raw = value / (4 * scale + 32)
            assert raw.isfinite().all() and float(raw.abs().max()) < 1
            ap, pr, map_k, p_k = evaluate(raw.cpu(), photos, labels[lo:hi], gallery_labels, split)
            metrics.setdefault(name, []).append((ap, pr))
            margins.setdefault(name, []).append((value[rows, good] - value[rows, bad]).cpu())
        if lo % 3072 == 0:
            print('EVALUATED', split, min(hi, len(sketches)), flush=True)

    stored = {name: torch.cat(rows) for name, rows in stored.items()}
    margins = {name: torch.cat(rows) for name, rows in margins.items()}
    metrics = {name: (torch.cat([r[0] for r in values]), torch.cat([r[1] for r in values])) for name, values in metrics.items()}
    reference_report = json.loads((reference.P / 'photo-text-competition-v1' / f'{split}.json').read_text())
    base_ap, base_pr = metrics['overlap']
    base_report = reference_report['results']['all_concepts_both_modalities']
    assert reference_report['coverage'] == coverage and reference_report['protocol'] == protocol
    assert float(base_ap.mean()) == base_report['mAP'] and float(base_pr.mean()) == base_report['precision']
    earlier = torch.load(reference.P / 'photo-text-competition-v1' / f'{split}-evidence.pt', map_location='cpu', weights_only=True)
    assert torch.equal(earlier['metrics']['all_concepts_both_modalities']['ap'], base_ap)
    earlier_top = earlier['metrics']['all_concept_normalization']['ap']
    cohorts = dict(covered_in_top8=stored['truth_in_top'],
                   covered_outside_top8=stored['truth_covered'] & ~stored['truth_in_top'],
                   uncovered=~stored['truth_covered'])
    groups = {name: dict(count=int(mask.sum()), delta_all_vs_top8=float((base_ap - earlier_top)[mask].mean()),
                         delta_all_vs_uniform_tail=float((base_ap - metrics['uniform_tail'][0])[mask].mean()))
              for name, mask in cohorts.items()}
    failures = margins['overlap'] <= EPS
    successes = margins['overlap'] > EPS
    results = {}
    for name, (ap, precision) in metrics.items():
        passed = margins[name] > EPS
        results[name] = dict(mAP=float(ap.mean()), precision=float(precision.mean()),
                             delta=float((ap - base_ap).mean()), repaired=int((passed & failures).sum()),
                             broken=int((~passed & successes).sum()), top_pair_correct=int(passed.sum()))
    primary = results['matched_mismatch']
    gate = primary['mAP'] > max(results[name]['mAP'] for name in ('overlap', 'permuted_mismatch')) and primary['repaired'] > primary['broken']
    evidence = OUT / f'{split}-evidence.pt'
    torch.save(dict(metrics=metrics, margins=margins, labels=labels, **stored), evidence)
    summary = dict(split=split, k_reference=8, sketch_scale=30, photo_scale=scale, baseline_replay_exact=True,
                   results=results, groups=groups, text_coupling=construction, checks=checks,
                   gate_passed=gate, overlap_failures=int(failures.sum()), mean_tail_mass=float(stored['tail_mass'].mean()),
                   queries=len(sketches), gallery=len(photos), coverage=coverage, protocol=protocol, map_k=map_k, p_k=p_k,
                   evidence_sha256=sha(evidence), full_benchmark=True, training=False, gradients=False,
                   inductive_inference=True, augmentation=False, seconds=time.monotonic() - start)
    (OUT / f'{split}.json').write_text(json.dumps(summary, indent=2))
    print('COMPLETE', split, json.dumps(dict(results=results, groups=groups, gate=gate)), flush=True)


if __name__ == '__main__':
    for argument in sys.argv[1:]:
        main(argument)
