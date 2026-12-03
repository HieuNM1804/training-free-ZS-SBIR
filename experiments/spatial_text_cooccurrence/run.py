"""Measure spatial information in frozen B/32 public-concept patch responses."""
from pathlib import Path
from types import SimpleNamespace
import hashlib
import json

import numpy as np
import torch
from torch.nn.functional import cosine_similarity

import reference_query as reference
from norm_data import gallery_paths

OUT = Path(__file__).resolve().parent
CHECKPOINT = Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt')
SPLITS = ('sketchy_1', 'sketchy_2', 'tuberlin')
TOLERANCE = 1e-10


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def grid_transition():
    coordinates = torch.cartesian_prod(torch.arange(7), torch.arange(7))
    transition = ((coordinates[:, None] - coordinates[None]).abs().sum(-1) == 1).double() / 4
    transition.diagonal().copy_(1 - transition.sum(dim=-1))
    assert torch.equal(transition, transition.T) and (transition.sum(-1) == 1).all()
    return transition


def joint(probability, transition):
    return probability.transpose(-1, -2) @ (transition @ probability) / 49


def affinity(left, right):
    return (left.sqrt() * right.sqrt()).sum(dim=(-1, -2))


def direct_walk(probabilities):
    field = probabilities.numpy().reshape(7, 7, 8)
    mass = np.zeros((8, 8))
    for row in range(7):
        for col in range(7):
            for dy, dx in [(0, 1), (1, 0), (0, -1), (-1, 0)]:
                y, x = row + dy, col + dx
                if 0 <= y < 7 and 0 <= x < 7:
                    neighbor = field[y, x]
                else:
                    neighbor = field[row, col]
                mass += np.outer(field[row, col], neighbor) / 196
    return mass


def classify(scores, labels, tolerance):
    margin = scores[:, 0] - scores[:, 1]
    success = (margin > tolerance).double() + .5 * (margin.abs() <= tolerance)
    return dict(pairs=len(margin), accuracy=float(success.mean()),
                class_macro=float(torch.stack([success[labels == c].mean() for c in labels.unique()]).mean()),
                ties=int((margin.abs() <= tolerance).sum()))


def evaluate(split, scales, model, dependencies):
    files = dict(
        profiles=reference.P / 'patch-semantic-dependence-v1' / f'{split}-profiles.pt',
        pairs=reference.P / 'pair-patch-context-v1' / f'reference-{split}.pt',
    )
    objects = {}
    for name, path in files.items():
        assert sha(path) == dependencies[split][name]
        objects[name] = torch.load(path, map_location='cpu', weights_only=True)
    pair_reference = objects['pairs']
    profiles = objects['profiles']['profiles']
    assert profiles['sketch'].shape == profiles['photo'].shape == (1024, 2, 49, 8)
    assert torch.equal(profiles['sketch'][:, 0], profiles['sketch'][:, 1]) or torch.allclose(
        profiles['sketch'][:, 0], profiles['sketch'][:, 1], atol=1e-6, rtol=0)
    sketch, photo = [(scales * profiles[name].double()).softmax(-1) for name in ('sketch', 'photo')]
    transition = grid_transition()
    permutation = torch.randperm(49, generator=torch.Generator().manual_seed(137))
    expected_s, expected_p = sketch.mean(-2), photo.mean(-2)
    local_s, local_p = joint(sketch, transition), joint(photo, transition)
    torch.testing.assert_close(local_s.sum(-1), expected_s, atol=1e-13, rtol=0)
    torch.testing.assert_close(local_p.sum(-1), expected_p, atol=1e-13, rtol=0)
    torch.testing.assert_close(local_s, local_s.transpose(-1, -2), atol=1e-13, rtol=0)
    independent = affinity(joint(sketch, torch.full_like(transition, 1/49)),
                           joint(photo, torch.full_like(transition, 1/49)))
    torch.testing.assert_close(independent, (expected_s.sqrt() * expected_p.sqrt()).sum(-1).square(), atol=1e-13, rtol=0)
    permuted = joint(photo[:, :, permutation], transition)
    torch.testing.assert_close(permuted.sum(-1), expected_p, atol=1e-13, rtol=0)
    for image, value in [(sketch, local_s), (photo, local_p)]:
        for i in [0, 137, 583]:
            for j in range(2):
                np.testing.assert_allclose(direct_walk(image[i, j]), value[i, j].numpy(), atol=1e-13, rtol=0)
    symmetry = torch.arange(49).reshape(7, 7).flip(1).flatten()
    torch.testing.assert_close(joint(sketch[:, :, symmetry], transition), local_s, atol=1e-13, rtol=0)
    scores = dict(grid=affinity(local_s, local_p), independent=independent,
                  within_patch=affinity(joint(sketch, torch.eye(49, dtype=torch.double)),
                                        joint(photo, torch.eye(49, dtype=torch.double))),
                  photo_positions_permuted=affinity(local_s, permuted))
    cache = torch.load(reference.P / 'layer-evidence-v1' / f'{split}-sketch.pt', map_location='cpu', weights_only=True)
    assert cache['paths'] == pair_reference['query_paths']
    _, gallery = gallery_paths(split)
    query = reference.query(model, cache['native'], k=8, beta=30.0)
    scores['beta30_baseline'] = cosine_similarity(query[:, None], gallery[pair_reference['pairs']], dim=-1).double()
    scores['historic_native_reference'] = pair_reference['scores']['native_posterior']
    labels = pair_reference['labels']
    failed = scores['beta30_baseline'][:, 0] <= scores['beta30_baseline'][:, 1] + 1e-7
    results = {}
    for name, values in scores.items():
        tolerance = 1e-7 if name in ('beta30_baseline', 'historic_native_reference') else TOLERANCE
        results[name] = dict(all=classify(values, labels, tolerance), baseline_failed=classify(values[failed], labels[failed], tolerance))
    primary = results['grid']
    gate = all(primary['all']['class_macro'] > row['all']['class_macro'] for name, row in results.items() if name != 'grid')
    gate &= primary['baseline_failed']['class_macro'] > .5
    evidence_path = OUT / f'{split}-evidence.pt'
    torch.save(dict(scores=scores, labels=labels, failed=failed), evidence_path)
    result = dict(split=split, results=results, gate_passed=gate, evidence_sha256=sha(evidence_path),
                  labels_used_only_to_select_and_evaluate_pairs=True, scale=scales,
                  current_baseline=dict(k=8, beta=30), original_profiles_have_native_selected_concepts=True,
                  independent_numpy_walk=True, preserved_endpoint_marginals=True,
                  training=False, gradients=False, augmentation=False, diagnostic_only=True, full_benchmark=False)
    (OUT / f'{split}.json').write_text(json.dumps(result, indent=2))
    print('RESULT', split, json.dumps({name: row['all']['class_macro'] for name, row in results.items()}), flush=True)


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    dependencies = json.loads((OUT / 'dependencies.json').read_text())
    cfg = json.loads((reference.B / 'config.json').read_text())
    assert cfg['assets']['constants.pt'] == sha(reference.B / 'constants.pt')
    weights = torch.load(reference.B / 'constants.pt', map_location='cpu', weights_only=True)
    model = SimpleNamespace(**{name: tensor.double() for name, tensor in weights.items() if not name.startswith('rotation_')})
    ckpt = torch.jit.load(str(CHECKPOINT), map_location='cpu')
    logit_scale = float(ckpt.state_dict()['logit_scale'].double().exp())
    del ckpt
    assert abs(logit_scale - 100) < 1e-3
    for split in SPLITS:
        evaluate(split, logit_scale, model, dependencies)
    print('COMPLETE', flush=True)


if __name__ == '__main__':
    main()
