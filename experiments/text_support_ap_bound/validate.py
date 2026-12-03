"""Verify saved dominance counts against a direct NumPy implementation."""
from pathlib import Path
import hashlib
import json

import numpy as np
import torch

OUT = Path('/kaggle/working/clip-rank/text-support-ap-bound-v1')


def counts(scores, positive, gap):
    relevant = scores[positive]
    irrelevant = scores[~positive]
    neg_counts = np.zeros(len(irrelevant), dtype=np.int64)
    pos_counts = []
    for start in range(0, len(relevant), 16):
        rows = relevant[start:start + 16]
        pos_counts.extend(np.all(irrelevant[None, :] - rows[:, None] > gap, axis=2).sum(axis=1))
        neg_counts += np.all(rows[:, None] - irrelevant[None, :] > gap, axis=2).sum(axis=0)
    return np.asarray(pos_counts), neg_counts


def compute_bound(pos_counts, neg_counts, map_k, p_k):
    positions = np.arange(1, len(pos_counts) + 1, dtype=np.int64)
    threshold = positions + np.sort(pos_counts)
    candidates = positions / threshold

    def valid(index, cutoff):
        required_negatives = cutoff - positions[index]
        return threshold[index] <= cutoff and np.count_nonzero(neg_counts <= positions[index]) >= required_negatives

    if map_k:
        relaxed_ap = max((candidates[:i + 1].mean() for i in range(len(candidates)) if valid(i, map_k)), default=0.0)
    else:
        relaxed_ap = candidates.mean()
    count = max((positions[i] for i in range(len(positions)) if valid(i, p_k)), default=0)
    return np.asarray([relaxed_ap, count / p_k, threshold[0], count])


def main():
    torch.set_num_threads(1)
    verified = {}
    for split in ('sketchy_1', 'sketchy_2', 'tuberlin'):
        summary = json.loads((OUT / f'{split}.json').read_text())
        path = OUT / f'{split}-evidence.pt'
        assert hashlib.sha256(path.read_bytes()).hexdigest() == summary['evidence_sha256']
        data = torch.load(path, weights_only=True, map_location='cpu')
        fixture = data['sample_row']
        scores = fixture['atoms'].numpy()
        relevant = fixture['relevant'].numpy()
        prefix = scores.cumsum(1) / np.arange(1, scores.shape[1] + 1)
        for name, coordinates in [('unrestricted', scores), ('monotone', prefix)]:
            pos, neg = counts(coordinates, relevant, fixture['margin'])
            assert pos.sum() == int(data['strict_dominance_pair_counts'][name][0])
            exact = compute_bound(pos, neg, summary['map_k'], summary['p_k'])
            saved = data['bounds'][name].numpy()
            assert np.allclose(exact, saved[0], rtol=0, atol=1e-14)
            assert (data['ap'] <= data['bounds'][name][:, 0] + 1e-7).all()
            assert abs(saved[:, 0].mean() - summary['bounds'][name]['map_upper']) < 1e-14
        verified[split] = dict(fixture_counts_match=True, summary_means_match=True,
                               baseline_containment_all_queries=True)
    print('VERIFIED', json.dumps(verified), flush=True)
    (OUT / 'independent-validation.json').write_text(json.dumps(verified, indent=2))


if __name__ == '__main__':
    main()
