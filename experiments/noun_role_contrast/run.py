"""Test a sketch-only noun-role contrast through the original text–RGB score."""
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
import argparse
import hashlib
import json
import re
import time

import torch
from torch.nn.functional import normalize

import reference_query as reference
from caption_encoder import CaptionEncoder, digest
from competition import sketch_logits
from diagnostics import per_query_metrics
from native_clip import build_model


OUTPUT = Path(__file__).resolve().parent
CHECKPOINT = Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt')
QUERY_HASH = 'ba204e4a4303d870e7a6e44e78fd69bf1a69ea303db8e6a5b4872e9470fc8b19'
SPLITS = ('sketchy_1', 'sketchy_2', 'tuberlin')
TEMPLATES = {
    'noun_order': 'a sketch of a {} and a {} .',
    'shape_verb': 'a sketch of a {} shaped like a {} .',
    'shape_adjective': 'a sketch of a {1} - shaped {0} .',
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_assets():
    package = reference.B
    config = json.loads((package / 'config.json').read_text())
    for name, checksum in config['assets'].items():
        assert sha(package / name) == checksum, name
    assert sha(Path(reference.__file__)) == QUERY_HASH
    words = json.loads((package / 'words.json').read_text())
    assert len(words) == len(set(words)) == 601
    constants = torch.load(package / 'constants.pt', map_location='cuda', weights_only=True)
    base = SimpleNamespace(**{name: value.double() for name, value in constants.items()
                              if not name.startswith('rotation_')})
    bank = torch.load(package / 'raw-text-bank.pt', map_location='cuda', weights_only=True)
    nouns = normalize(bank['source'].double(), dim=-1)
    archived = torch.jit.load(str(CHECKPOINT), map_location='cpu')
    clip = build_model(archived.state_dict()).float().cuda().eval().requires_grad_(False)
    assert digest(clip) == config['clip_parameter_sha256']
    return base, words, nouns, clip, config['clip_parameter_sha256']


def orthogonal_complement(vectors, basis):
    coefficients = (basis * vectors[:, None]).sum(-1)
    return vectors - (coefficients[:, :, None] * basis).sum(1)


def pullback(base):
    vectors = (base.atoms * base.input_scale) @ base.input_basis.T
    vectors = vectors - (vectors @ base.common) @ base.common.T
    return vectors - (vectors @ base.domain) @ base.domain.T


def text_differences(encoder, words, pairs):
    differences = {}
    for name, template in TEMPLATES.items():
        prompts = [template.format(words[a], words[b]) for left, right in pairs.tolist()
                   for a, b in ((left, right), (right, left))]
        tokens = encoder.tokens(prompts).reshape(len(pairs), 2, -1).sort(-1).values
        assert tokens[:, 0].equal(tokens[:, 1]), name
        values = encoder.encode(prompts).cuda().double().reshape(len(pairs), 2, -1)
        differences[name] = values[:, 0] - values[:, 1]
    return differences


def matched_directions(differences, nouns, old_nouns, pairs):
    a, b = pairs.T
    old_margin = normalize(old_nouns[a] - old_nouns[b], dim=-1)
    noun_basis = torch.stack((nouns[a], nouns[b], old_margin), dim=1)
    _, singular, basis = torch.linalg.svd(noun_basis, full_matrices=False)
    tolerance = noun_basis.shape[-1] * torch.finfo(noun_basis.dtype).eps
    basis = basis * (singular > tolerance * singular[:, :1])[:, :, None]
    order = normalize(orthogonal_complement(differences['noun_order'], basis), dim=-1)
    role_basis = torch.cat((basis, order[:, None]), dim=1)
    verb = orthogonal_complement(differences['shape_verb'], role_basis)
    adjective = orthogonal_complement(differences['shape_adjective'], role_basis)
    error = max(float((d[:, None] * role_basis).sum(-1).abs().max()) for d in (verb, adjective))
    assert error < 1e-10, error
    return {
        'native_noun': normalize(nouns[a] - nouns[b], dim=-1),
        'noun_order': order,
        'shape_verb_raw': normalize(differences['shape_verb'], dim=-1),
        'shape_verb': normalize(verb, dim=-1),
        'shape_adjective': normalize(adjective, dim=-1),
    }, {'max_residual_basis_dot': error,
        'shape_verb_residual_mean_norm': float(verb.norm(dim=-1).mean()),
        'shape_adjective_residual_mean_norm': float(adjective.norm(dim=-1).mean())}


def text_query(base, ids, weights):
    mixture = (base.target[ids] * weights[:, :, None]).sum(1)
    output = ((mixture @ base.output_basis) * base.output_scale) @ base.output_basis.T
    return normalize(output, dim=-1).float()


def query_vectors(base, encoder, words, nouns, sketches):
    logits = sketch_logits(base, sketches)
    values, ids = logits.topk(8, dim=-1)
    weights = values.softmax(-1)
    pairs, inverse = ids[:, :2].sort(-1).values.unique(dim=0, return_inverse=True)
    a, b = pairs[inverse].T
    baseline = reference.query(base, sketches, k=8, beta=30.0)
    replay_error = float((text_query(base, ids, weights) - baseline).abs().max())
    assert replay_error < 1e-7, replay_error
    raw = normalize(sketches.double(), dim=-1)
    old_nouns = pullback(base)
    baseline_margin = (raw * (old_nouns[a] - old_nouns[b])).sum(-1)
    assert torch.equal(baseline_margin.sign(), (logits.gather(1, a[:, None]) -
                                              logits.gather(1, b[:, None])).squeeze(1).sign())
    directions, checks = matched_directions(text_differences(encoder, words, pairs), nouns, old_nouns, pairs)
    margins = {name: (raw * value[inverse]).sum(-1) for name, value in directions.items()}
    swaps = {'baseline': torch.zeros_like(a, dtype=torch.bool),
             'always_swap': torch.ones_like(a, dtype=torch.bool)}
    for name, margin in margins.items():
        swaps[name] = torch.where(ids[:, 0] == a, margin < 0, margin > 0)
    variants = {'baseline': baseline}
    for name, swap in swaps.items():
        if name == 'baseline':
            continue
        updated = weights.clone()
        updated[swap, :2] = weights[swap, :2].flip(-1)
        assert torch.equal(updated.sort(-1).values, weights.sort(-1).values)
        assert torch.equal(updated[:, 2:], weights[:, 2:])
        variants[name] = text_query(base, ids, updated)
    assert all(t.shape == (len(sketches), 512) and t.isfinite().all() for t in variants.values())
    assert encoder.truncated == 0
    checks.update(baseline_replay_error=replay_error, unique_noun_pairs=len(pairs), all_token_multisets_equal=True,
                  projected_roles_agreement=float((swaps['shape_verb'] == swaps['shape_adjective']).double().mean()))
    return variants, ids.cpu(), {n: m.cpu() for n, m in margins.items()}, {n: x.cpu() for n, x in swaps.items()}, checks


def exact_names(split, labels, words):
    def canonical(word):
        return re.sub('[^a-z0-9]', '', word.lower())

    indices = defaultdict(list)
    for i, word in enumerate(words):
        indices[canonical(word)].append(i)
    classes = json.loads((reference.P / 'sketchy/classes.json').read_text())[split]
    known = [indices[canonical(c)] for c in classes]
    mapped = torch.tensor([match[0] if len(match) == 1 else -1 for match in known])
    return mapped[labels]


def summarize(aps, precisions, ids, truth, swaps):
    first = truth == ids[:, 0]
    second = truth == ids[:, 1]
    other = (ids[:, 2:] == truth[:, None]).any(-1)
    masks = {'rank1': first, 'rank2': second, 'ranks3_8': other,
             'outside_top8': (truth >= 0) & ~(first | second | other), 'name_absent': truth < 0}
    assert sum(int(mask.sum()) for mask in masks.values()) == len(ids)
    assert first.any() and second.any()
    outcomes = {}
    for name, ap in aps.items():
        delta = ap - aps['baseline']
        keep = float((~swaps[name][first]).double().mean())
        repair = float(swaps[name][second].double().mean())
        outcomes[name] = {
            'mAP': float(ap.mean()), 'precision': float(precisions[name].mean()),
            'mAP_change': float(delta.mean()), 'swaps': int(swaps[name].sum()),
            'rank1_retention': keep, 'rank2_repair': repair, 'balanced_name_accuracy': (keep + repair) / 2,
            'cohorts': {label: {'count': int(mask.sum()),
                                'AP_change': float(delta[mask].mean()) if mask.any() else None}
                        for label, mask in masks.items()},
        }
    return outcomes


@torch.inference_mode()
def run(split, base, words, nouns, clip, fingerprint, official):
    started = time.monotonic()
    all_sketches, gallery, labels, photo_labels, coverage = reference.load_split(split)
    counts = {row['split']: row for row in json.loads((reference.B / 'reference-results.json').read_text())}
    assert coverage == counts[split]['coverage']
    indices = torch.tensor(sorted(range(len(all_sketches)), key=lambda i:
                                  hashlib.sha256(f'noun-role-contrast-v1:{split}:{i}'.encode()).digest())[:1024])
    sketches = all_sketches[indices]
    labels = labels[indices]
    condition, ids, margins, swaps, checks = query_vectors(base, CaptionEncoder(clip), words, nouns, sketches)
    truth = exact_names(split, labels, words)
    measure = per_query_metrics()
    aps, precisions = {}, {}
    for name, query in condition.items():
        aps[name], precisions[name], map_k, p_k = measure(query, gallery, labels, photo_labels, split)
        print('EVALUATED', split, name, float(aps[name].mean()), flush=True)
    ap, pr, ap_cutoff, precision_cutoff = reference._retrieval_metrics(
        condition['baseline'][:17], gallery, labels[:17], photo_labels, split)
    assert aps['baseline'][:17].mean() == ap and precisions['baseline'][:17].mean() == pr
    assert (map_k, p_k) == (ap_cutoff, precision_cutoff)
    outcomes = summarize(aps, precisions, ids, truth, swaps)
    floor = max(0.5, outcomes['native_noun']['balanced_name_accuracy'],
                outcomes['noun_order']['balanced_name_accuracy'])
    gate = all(outcomes[name]['balanced_name_accuracy'] > floor and outcomes[name]['mAP_change'] > 0
               for name in ('shape_verb', 'shape_adjective'))
    path = OUTPUT / f'{split}-evidence.pt'
    torch.save(dict(indices=indices, ids=ids, truth=truth, labels=labels, swaps=swaps,
                    margins=margins, aps=aps, precisions=precisions), path)
    result = dict(split=split, sampled_queries=len(sketches), total_queries=len(all_sketches), gallery=len(gallery),
                  coverage=coverage, protocol=official, map_k=map_k, p_k=p_k,
                  full_benchmark=False, inductive_inference=True, training=False, gradients=False,
                  augmentation=False, prompt_average=False, reference='beta30-text-baseline-v1',
                  checkpoint_sha256=fingerprint, score='text_query_cosine_with_native_rgb',
                  checks=checks, results=outcomes, promotion_gate=gate,
                  swap_oracle_map=float(torch.maximum(aps['baseline'], aps['always_swap']).mean()),
                  evidence_sha256=sha(path), seconds=time.monotonic() - started)
    (OUTPUT / f'{split}.json').write_text(json.dumps(result, indent=2))
    print('COMPLETE', split, 'gate', gate, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('splits', nargs='+', choices=SPLITS)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    official = reference.protocol()
    base, words, nouns, clip, fingerprint = load_assets()
    for split in args.splits:
        assert not (OUTPUT / f'{split}.json').exists()
        run(split, base, words, nouns, clip, fingerprint, official)
    assert digest(clip) == fingerprint and all(p.grad is None and not p.requires_grad for p in clip.parameters())


if __name__ == '__main__':
    main()
