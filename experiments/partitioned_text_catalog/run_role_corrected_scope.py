"""Test shape-sensitive correction of the generic sketch group evidence."""
from pathlib import Path
import hashlib
import json
import sys
import time

import torch
from torch.nn.functional import normalize

from cue_role_audit import cue_residual, readout
from run_marginal import (ARMS, Partition, entropy, entropy_matched_posterior, evaluate_catalog, load_assets,
                          reference, sha, sketch_logits, summarize_metrics)
from scope_condition import condition_on_sketch


OUT = Path(__file__).resolve().parent
PRIOR = reference.P / 'scope-conditioned-photo-v1'


def reweight_generic(generic, correction):
    stable = correction - correction.max(-1, keepdim=True).values
    new_weights = generic.clamp_min(0) * stable.exp()
    return new_weights * (generic.sum(-1, keepdim=True) / new_weights.sum(-1, keepdim=True))


@torch.inference_mode()
def main(splits):
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    official = reference.protocol()
    config = json.loads((reference.B / 'config.json').read_text())
    words_path = reference.B / 'words.json'
    assert sha(words_path) == config['assets']['words.json']
    words = json.loads(words_path.read_text())
    _, banks, role_error, permutation = readout(words, config)
    residual = cue_residual(banks)
    residual_hash = hashlib.sha256(residual.cpu().numpy().tobytes()).hexdigest()
    _, bank, model = load_assets()
    partition = Partition(bank['assignments'], 601)
    arms = {name: ARMS[name] for name in ('fixed', 'marginal_photo')}
    for split in splits:
        started = time.monotonic()
        data = reference.load_split(split)
        sketches, photos, labels, _, coverage = data
        corrections = []
        for block in sketches.split(32):
            visual = normalize(block.double(), dim=-1)
            native = visual @ bank['source'][:601].T
            target = entropy(sketch_logits(model, block))
            _, scale = entropy_matched_posterior(native, target, bank['photo_scale'])
            corrections.append(scale[:, None] * (visual @ residual.T))
        corrections = iter(corrections)
        role_checks = {}

        def add_scores(query, gallery, scores):
            correction = next(corrections)
            conditional = condition_on_sketch(query, gallery, scores)['conditional']
            anchors, detail, _ = query['fixed']
            generic = anchors - detail.double()
            out = dict(conditional=conditional)
            for name, change in (('shape_contrast', correction), ('texture_contrast', -correction),
                                 ('permuted_contrast', correction[:, permutation])):
                updated = reweight_generic(generic, change)
                out[name] = conditional + (updated - generic) @ gallery['fixed'][0].T
                if name not in role_checks:
                    mass_error = float((updated.sum(-1) - generic.sum(-1)).abs().max())
                    centered_error = float((reweight_generic(generic, change + 7) - updated).abs().max())
                    role_checks[name] = dict(mass_error=mass_error, shift_invariance_error=centered_error)
                    assert max(mass_error, centered_error) < 2e-12
            return out

        metrics, checks, (map_k, p_k), _ = evaluate_catalog(
            split, data, bank, model, partition, arms, extra_scores=add_scores)
        assert next(corrections, None) is None
        checks['contrast'] = role_checks
        checks['residual_orthogonality_error'] = role_error
        old = json.loads((PRIOR / f'{split}.json').read_text())
        path = PRIOR / f'{split}-evidence.pt'
        assert sha(path) == old['evidence_sha256'] and coverage == old['coverage']
        previous = torch.load(path, map_location='cpu', weights_only=True)
        assert previous['labels'].equal(labels)
        for name in (*arms, 'conditional'):
            assert all(a.equal(b) for a, b in zip(metrics[name], previous['metrics'][name])), name
        groups = previous['groups']
        rows = summarize_metrics(metrics, metrics['conditional'][0], groups)
        path = OUT / f'{split}-evidence.pt'
        torch.save(dict(metrics=metrics, labels=labels, groups=groups), path)
        report = dict(split=split, results=rows, checks=checks, exact_per_query_reference=True,
                      training=False, gradients=False, inductive_inference=True, augmentation=False,
                      full_benchmark=True, queries=len(sketches), gallery=len(photos), protocol=official, coverage=coverage,
                      map_k=map_k, p_k=p_k, evidence_sha256=sha(path), cue_residual_sha256=residual_hash,
                      seconds=time.monotonic() - started)
        (OUT / f'{split}.json').write_text(json.dumps(report, indent=2))
        print('COMPLETE', split, json.dumps({name: row['mAP'] for name, row in rows.items()}), flush=True)


if __name__ == '__main__':
    main(sys.argv[1:])
