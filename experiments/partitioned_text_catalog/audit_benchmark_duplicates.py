"""Count byte-identical gallery inputs with different official relevance labels."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys
import time

import torch

from output_kernel_relations_audit import official_paths
from run_marginal import reference, sha


OUT = Path(__file__).resolve().parent
PAIR_SOURCE = reference.P / 'fine-word-identity-v1'
SAMPLE_SOURCE = reference.P / 'semantic-contour-v1'


def digest(path):
    with open(path, 'rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def pair_collisions(path, photo_labels, photo_hashes, sample):
    evidence = torch.load(path, weights_only=True, map_location='cpu')
    result = {}
    row = evidence['pair_records']
    for column, cohort in enumerate(('hard', 'coarse_matched')):
        pairs = row['pairs'][:, column]
        labels = photo_labels[pairs]
        assert evidence['labels'].equal(labels[:, 0])
        assert (labels[:, 0] != labels[:, 1]).all()
        collision = torch.tensor([photo_hashes[a] == photo_hashes[b] for a, b in pairs.tolist()])
        scores = row['scores']['conditional'][:, column]
        tied = scores[:, 0] == scores[:, 1]
        collision_pairs = pairs[collision]
        result[cohort] = {
            'official_queries': len(pairs),
            'exact_score_ties': int(tied.sum()),
            'opposite_label_byte_collisions': len(collision_pairs),
            'ties_with_equal_image_bytes': int((tied & collision).sum()),
            'exact_score_ties_on_old_sample': int(tied[sample].sum()),
            'byte_collisions_on_old_sample': int(collision[sample].sum()),
            'distinct_colliding_image_pairs': len(collision_pairs.unique(dim=0)),
            'distinct_colliding_digests': len({photo_hashes[index] for index in collision_pairs[:, 0].tolist()}),
        }
    return result


def main(split):
    started = time.monotonic()
    torch.set_num_threads(2)
    paired = PAIR_SOURCE / f'{split}-evidence.pt'
    sample_file = SAMPLE_SOURCE / f'{split}-evidence.pt'
    pair_report = json.loads((PAIR_SOURCE / f'{split}.json').read_text())
    sample_report = json.loads((SAMPLE_SOURCE / f'{split}.json').read_text())
    assert sha(paired) == pair_report['evidence_sha256']
    assert sha(sample_file) == sample_report['evidence_sha256']
    coverage = pair_report['coverage']
    assert coverage == sample_report['coverage']
    sample = torch.load(sample_file, weights_only=True, map_location='cpu')['index']
    gallery = official_paths(split, coverage)['photo']
    names = json.loads((reference.P / 'sketchy/classes.json').read_text())[split]
    label_index = {name: i for i, name in enumerate(names)}
    photo_labels = torch.tensor([label_index[Path(path).parent.name] for path in gallery])
    with ThreadPoolExecutor(max_workers=4) as pool:
        digests = list(pool.map(digest, gallery))
    by_hash = defaultdict(list)
    for index, value in enumerate(digests):
        by_hash[value].append(index)
    duplicates = {value: ids for value, ids in by_hash.items() if len(ids) > 1}
    conflicts = {}
    for value, ids in duplicates.items():
        labels = photo_labels[ids].tolist()
        if len(set(labels)) > 1:
            conflicts[value] = dict(indices=ids, labels=labels)
    class_counts = Counter(label for group in conflicts.values() for label in group['labels'])
    cross_label_pairs = sum(
        (len(group['labels']) ** 2 - sum(n ** 2 for n in Counter(group['labels']).values())) // 2
        for group in conflicts.values()
    )
    results = pair_collisions(paired, photo_labels, digests, sample)
    detail = dict(gallery_count=len(gallery), unique_digests=len(by_hash),
                  duplicate_groups=len(duplicates), duplicate_entries=sum(map(len, duplicates.values())),
                  conflicting_digest_groups=len(conflicts), conflicting_entries=sum(class_counts.values()),
                  conflicting_class_count=len(class_counts), cross_label_unordered_pairs=cross_label_pairs)
    digest_path = OUT / f'{split}-gallery-sha256.txt'
    digest_path.write_text('\n'.join(digests) + '\n')
    report = dict(split=split, diagnostic_only=True, training=False, gallery_scope='official',
                  coverage=coverage, protocol=pair_report['protocol'], gallery=detail,
                  ties=results, conflicts=conflicts, whole_gallery_hashes_sha256=sha(digest_path),
                  hard_pair_sha256=pair_report['evidence_sha256'], sample_sha256=sample_report['evidence_sha256'],
                  seconds=time.monotonic() - started)
    result = OUT / f'{split}.json'
    temp = result.with_suffix('.tmp')
    temp.write_text(json.dumps(report, indent=2))
    temp.replace(result)
    print('COMPLETE', split, detail, results, flush=True)


if __name__ == '__main__':
    for split in sys.argv[1:]:
        main(split)
