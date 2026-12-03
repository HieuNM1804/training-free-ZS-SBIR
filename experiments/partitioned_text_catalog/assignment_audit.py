"""Audit public vocabulary assignments under the fixed CLIP sketch and photo prompts."""
from pathlib import Path
import hashlib
import json
import re

import torch


ROOT = Path('/kaggle/working/clip-rank')
CATALOG = ROOT / 'partitioned-text-catalog-v1'
RETRIEVAL = ROOT / 'marginal-catalog-evidence-v1'
OUT = Path(__file__).resolve().parent
ANCHORS = 601
NAMES = ('sketch', 'photo', 'shared')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def assign(source, target):
    assigned, regrets = [], []
    for sketch, photo in zip(source.split(512), target.split(512)):
        s = sketch @ source[:ANCHORS].T
        p = photo @ target[:ANCHORS].T
        sr = s.max(1, keepdim=True).values - s
        pr = p.max(1, keepdim=True).values - p
        selections = torch.stack((s.argmax(1), p.argmax(1), torch.maximum(sr, pr).argmin(1)), dim=1)
        both = torch.stack((sr.gather(1, selections), pr.gather(1, selections)), dim=-1)
        assigned.append(selections)
        regrets.append(both)
    return torch.cat(assigned), torch.cat(regrets)


def verify_assignment(source, target, assigned, regret):
    error = 0.
    for word in range(ANCHORS, len(assigned), 79):
        s = source[:ANCHORS] @ source[word]
        p = target[:ANCHORS] @ target[word]
        bridge = s.max().item(), p.max().item()
        candidates = [max(bridge[0] - x, bridge[1] - y) for x, y in zip(s.tolist(), p.tolist())]
        worst = regret[word, 2].max().item()
        error = max(error, abs(min(candidates) - worst), abs(candidates[int(assigned[word, 2])] - worst))
    assert error < 1e-12
    return error


def retrospective(split, names, assignments):
    def normalized(text):
        return re.sub('[^a-z0-9]', '', text.lower())

    by_name = {}
    for i, name in enumerate(names):
        by_name.setdefault(normalized(name), []).append(i)
    taxonomy = json.loads((ROOT / 'sketchy/classes.json').read_text())[split]
    matched = [by_name.get(normalized(name), []) for name in taxonomy]
    r = json.loads((RETRIEVAL / f'{split}.json').read_text())
    path = RETRIEVAL / f'{split}-evidence.pt'
    assert sha(path) == r['evidence_sha256']
    e = torch.load(path, weights_only=True, map_location='cpu')
    assert len(e['labels']) == r['queries']
    labels, traced = e['labels'], e['query_cases']
    chosen = torch.tensor([ids[0] if len(ids) == 1 else -1 for ids in matched])[labels]
    eligible = chosen >= ANCHORS
    assert eligible.equal(traced['expanded'])
    joint = assignments[chosen.clamp_min(0)]
    old = e['metrics']['fixed'][0]
    groups = {}
    for group, mask in (('same_anchor', eligible & (joint[:, 0] == joint[:, 1])),
                        ('different_anchors', eligible & (joint[:, 0] != joint[:, 1]))):
        block = dict(queries=int(mask.sum()), classes=int(labels[mask].unique().numel()),
                     original_group_top8=int((traced['before'] & mask).sum()),
                     marginalized_group_top8=int((traced['after'] & mask).sum()))
        if mask.any():
            block.update(fixed_mAP=float(old[mask].mean()),
                         photo_update=float((e['metrics']['marginal_photo'][0] - old)[mask].mean()),
                         sketch_update=float((e['metrics']['marginal_sketch'][0] - old)[mask].mean()))
        groups[group] = block
    return groups


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    catalog = json.loads((CATALOG / 'construction.json').read_text())
    bank_path = CATALOG / 'text_bank.pt'
    words_path = CATALOG / 'words20k.json'
    assert sha(bank_path) == catalog['text_bank_sha256'] and sha(words_path) == catalog['vocabulary_sha256']
    bank = torch.load(bank_path, map_location='cpu', weights_only=True)
    assigned, regret = assign(bank['source'], bank['target'])
    assert assigned[:, 1].equal(bank['assignments'])
    assert assigned[:ANCHORS].equal(torch.arange(ANCHORS).expand(3, -1).T)
    stable = assigned[:, 0] == assigned[:, 1]
    assert (assigned[stable, 0] == assigned[stable, 2]).all()
    worst = regret.max(-1).values
    assert (worst[:, 2, None] <= worst[:, :2] + 1e-14).all()
    explicit_error = verify_assignment(bank['source'], bank['target'], assigned, regret)

    names = json.loads(words_path.read_bytes())
    assignment_file = OUT / 'assignments.pt'
    torch.save(dict(assigned=assigned, regret=regret), assignment_file)
    report = dict(words=len(assigned), alternatives=len(assigned) - ANCHORS,
                  count_same_anchor=int(stable[ANCHORS:].sum()),
                  count_shared_changes_photo=int((assigned[:, 2] != assigned[:, 1]).sum()),
                  count_shared_third_anchor=int(((assigned[:, 2] != assigned[:, 1]) &
                                                 (assigned[:, 2] != assigned[:, 0])).sum()),
                  mean_worst_regret={role: float(worst[~stable, i].mean()) for i, role in enumerate(NAMES)},
                  explicit_minimax_error=explicit_error, original_assignment_exact=True,
                  assets=dict(text_bank=catalog['text_bank_sha256'], vocabulary=catalog['vocabulary_sha256']),
                  assignments_sha256=sha(assignment_file),
                  splits={split: retrospective(split, names, assigned) for split in ('sketchy_1', 'sketchy_2', 'tuberlin')},
                  diagnostics_only=True, training=False, gradients=False)
    (OUT / 'summary.json').write_text(json.dumps(report, indent=2))
    print('COMPLETE', json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
