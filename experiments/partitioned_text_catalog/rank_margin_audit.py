"""Measure where spatial word reordering can change a fixed sketch–photo decision."""
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn.functional import normalize

from calibration import assign_weights_by_rank
from contour_name_audit import exact_names
from run_marginal import CATALOG, Partition, PhotoEvidence, Scope, entropy, entropy_matched_posterior, load_assets
from run_marginal import reference, represent, sha, sketch_logits
from semantic_contour_audit import ANCHORS, CHECKPOINT, build_model, official_paths, parameter_digest
from sketch_ink_evidence import read_sketches


OUT = Path(__file__).resolve().parent
PAIRS = reference.P / 'fine-word-identity-v1'
DUPLICATES = reference.P / 'duplicate-gallery-audit-v1'
FACTORIAL = reference.P / 'patch-support-factorial-v1-run'
ORACLES = ('accept_true_group', 'accept_true_child', 'accept_both', 'correct_scope_and_word',
           'only_true_group', 'only_true_word')


def photo_bank(photos, bank, partition, scope):
    target = bank['target']
    scale = bank['photo_scale']
    original = PhotoEvidence.encode(photos, target[:ANCHORS], scale)
    simple = (original.logits - original.log_partition[:, None]).exp()
    features = normalize(photos.double(), dim=-1).float()
    text = target.float()
    chunks = []
    for start in range(0, len(photos), 192):
        stop = start + 192
        anchors = original.logits[start:stop]
        words = scale * (features[start:stop] @ text.T)
        words[:, :ANCHORS] = anchors.float()
        chunks.append(represent(scope, partition, simple[start:stop], anchors, words, ('marginal',), None)['marginal'])
    return simple, *(torch.cat(values) for values in zip(*chunks))


def group_basis(scope, words, ids, gallery, assignments):
    q = torch.ones((len(words), ANCHORS), device=words.device, dtype=words.dtype)
    detail, sketch_words = scope.represent(q, words, True)
    generic, broad, photo_detail, photo_words = (x[ids].double() for x in gallery)
    product = sketch_words[:, None, None, :].double() * photo_words
    origin = (1 - detail[:, None, None, :]) * generic + detail[:, None, None, :] * broad
    identity = origin.new_zeros(origin.shape)
    identity.scatter_add_(-1, assignments.expand_as(product), product)
    basis = origin - detail[:, None, None, :] * photo_detail + identity
    return basis, origin, detail, (generic, broad, photo_detail, photo_words)


def swaps(q, group):
    rows = torch.arange(len(q), device=q.device)
    best = q.argmax(-1)
    changed = q.clone()
    changed[rows, best] = q[rows, group]
    changed[rows, group] = q[rows, best]
    assert changed.sort(-1).values.equal(q.sort(-1).values)
    return changed, best


def weighted(basis, posterior):
    return (basis * posterior[:, None, None, :]).sum(-1)


def word_oracle(basis, detail, gallery, gold, group, sizes):
    rows = torch.arange(len(gold), device=gold.device)
    generic, broad, photo_detail, photo_words = gallery
    before = basis[rows, :, :, group]
    scope = detail[rows, group, None, None]
    coarse = generic[rows, :, :, group]
    fine = (broad[rows, :, :, group] - photo_detail[rows, :, :, group]
            + photo_words[rows, :, :, gold.clamp_min(0)] * (sizes[group] - 1).clamp_min(1).double().sqrt()[:, None, None])
    only_word = (1 - scope) * coarse + scope * fine
    known = (gold >= 0)[:, None, None]
    child = (gold >= ANCHORS)[:, None, None]
    unchanged_scope = torch.where(child, only_word, before)
    correct_scope = torch.where(child, fine, coarse)
    return (unchanged_scope - before, torch.where(known, correct_scope - before, 0.), before,
            torch.where(known, correct_scope, before))


def result_rows(evidence):
    labels = evidence['labels'].numpy()
    distinct = evidence['distinct'].numpy()
    truth = evidence['truth'].numpy()
    scores = {key: value.numpy() for key, value in evidence['scores'].items()}
    results = {}
    eps = 32 * np.finfo(np.float64).eps
    for col, name in enumerate(('hard', 'matched')):
        table = {}
        win = {key: x[:, col, 0] - x[:, col, 1] > eps * np.abs(x[:, col]).max(-1) for key, x in scores.items()}
        old = win['conditional']
        keep = distinct[:, col]
        sections = {
            'distinct': keep,
            'errors': keep & ~old,
            'covered_errors': keep & ~old & (truth >= 0),
            'anchor_errors': keep & ~old & (truth >= 0) & (truth < ANCHORS),
            'child_errors': keep & ~old & (truth >= ANCHORS),
            'uncovered_errors': keep & ~old & (truth == -1),
            'correct_anchor_errors': keep & ~old & (truth >= 0) & evidence['native_group_correct'].numpy(),
        }
        for cohort, selected in sections.items():
            arms = {}
            for key, decision in win.items():
                eligible = selected
                if key in ORACLES:
                    eligible = selected & (truth >= (ANCHORS if key == 'accept_true_child' else 0))
                groups = [eligible & (labels == group) for group in np.unique(labels[eligible])]
                if not groups:
                    continue
                arms[key] = dict(count=int(eligible.sum()), classes=len(groups), wins=int((decision & eligible).sum()),
                                 class_macro=float(np.mean([decision[g].mean() for g in groups])),
                                 repaired=int((eligible & ~old & decision).sum()),
                                 harmed=int((eligible & old & ~decision).sum()))
            table[cohort] = dict(count=int(selected.sum()), classes=len(np.unique(labels[selected])), scores=arms)
        results[name] = table
    return results


@torch.inference_mode()
def main(split):
    start = time.monotonic()
    pair_report = json.loads((PAIRS / f'{split}.json').read_text())
    rank_report = json.loads((FACTORIAL / f'{split}.json').read_text())
    duplicate_report = json.loads((DUPLICATES / f'{split}.json').read_text())
    prior_path, rank_path = (place / f'{split}-evidence.pt' for place in (PAIRS, FACTORIAL))
    assert sha(prior_path) == pair_report['evidence_sha256'] and sha(rank_path) == rank_report['evidence_sha256']
    past = torch.load(prior_path, map_location='cpu', weights_only=True)
    full_rank = torch.load(rank_path, map_location='cpu', weights_only=True)
    catalog, bank, config = load_assets()
    torch.backends.cudnn.allow_tf32 = False
    protocol = reference.protocol()
    sketches, photos, labels, photo_labels, coverage = reference.load_split(split)
    assert all(item['protocol'] == protocol and item['coverage'] == coverage
               for item in (pair_report, rank_report, duplicate_report))
    assert labels.equal(past['labels']) and labels.equal(full_rank['labels'])
    assert catalog['text_bank_sha256'] == rank_report['catalog_sha256']
    trace = past['pair_records']
    pair_ids = trace['pairs']
    assert (photo_labels[pair_ids[:, :, 0]] == labels[:, None]).all()
    assert (photo_labels[pair_ids[:, :, 1]] != labels[:, None]).all()
    original = trace['scores']['conditional'].double()
    no_identity = trace['scores']['neutral_identity'].double()
    digest_file = DUPLICATES / f'{split}-gallery-sha256.txt'
    assert sha(digest_file) == duplicate_report['whole_gallery_hashes_sha256']
    digests = np.array(digest_file.read_text().splitlines())
    distinct = torch.from_numpy(digests[pair_ids[:, :, 0]] != digests[pair_ids[:, :, 1]])
    paths = official_paths(split, coverage)
    ckpt = torch.jit.load(str(CHECKPOINT), map_location='cpu')
    model = build_model(ckpt.state_dict()).float().cuda().eval().requires_grad_(False)
    del ckpt
    assert parameter_digest(model) == rank_report['model_sha256']
    patch, checks = read_sketches(paths['sketch'], sketches, bank['source'][:ANCHORS], bank['photo_scale'], model)
    assert parameter_digest(model) == rank_report['model_sha256']
    assert all(not value.requires_grad and value.grad is None for value in model.parameters())
    del model

    vocabulary_path = CATALOG / 'words20k.json'
    assert sha(vocabulary_path) == catalog['vocabulary_sha256']
    words = json.loads(vocabulary_path.read_text())
    categories = json.loads((reference.P / 'sketchy/classes.json').read_text())[split]
    truth = exact_names(words, categories)[labels]
    assert torch.where(truth[truth >= 0] < ANCHORS, 0, 1).equal(past['groups'][truth >= 0])
    assignments = bank['assignments']
    assert assignments[:ANCHORS].equal(torch.arange(ANCHORS, device=assignments.device))
    partition = Partition(assignments, ANCHORS)
    scope = Scope(partition)
    gallery = photo_bank(photos, bank, partition, scope)
    source = bank['source']
    source32 = source.float()
    all_scores, group_prediction, summary, fixtures = {}, [], {}, {}
    for lo in range(0, len(sketches), 32):
        hi = lo + 32
        visual = normalize(sketches[lo:hi].double(), dim=-1)
        response = visual @ source[:ANCHORS].T
        native, scale = entropy_matched_posterior(response, entropy(sketch_logits(config, sketches[lo:hi])),
                                                  bank['photo_scale'])
        local_words = scale[:, None].float() * (visual.float() @ source32.T)
        local_words[:, :ANCHORS] = (scale[:, None] * response).float()
        basis, coarse, detail, photo = group_basis(scope, local_words, pair_ids[lo:hi], gallery, assignments)
        base = original[lo:hi].cuda()
        baseline_explicit = weighted(basis, native)
        summary['reference_error'] = max(summary.get('reference_error', 0.), float((base - baseline_explicit).abs().max()))
        summary['neutral_error'] = max(summary.get('neutral_error', 0.),
                                       float((no_identity[lo:hi].cuda() - weighted(coarse, native)).abs().max()))
        gold = truth[lo:hi].cuda()
        group = assignments[gold.clamp_min(0)]
        swapped, best = swaps(native, group)
        swapped = torch.where((gold >= 0)[:, None], swapped, native)
        group_prediction.append(((best == group) & (gold >= 0)).cpu())
        reword, rescope, pure_group, pure_exact = word_oracle(basis, detail, photo, gold, group, partition.sizes)
        mass = native.gather(-1, group[:, None])[:, :, None]
        swapped_mass = swapped.gather(-1, group[:, None])[:, :, None]
        changed_group = base + weighted(basis, swapped - native)
        direction = basis[:, :, 0] - basis[:, :, 1]
        oracle = assign_weights_by_rank(native[:, None, :].expand_as(direction).reshape(-1, ANCHORS),
                                       direction.reshape(-1, ANCHORS)).reshape_as(direction)
        optimum = (oracle * direction).sum(-1)
        maximum = base[:, :, 0] + (optimum - (direction * native[:, None]).sum(-1))
        scores = dict(conditional=base, coarse_only=no_identity[lo:hi].cuda(),
                      accept_true_group=changed_group, accept_true_child=base + mass * reword,
                      accept_both=changed_group + swapped_mass * reword,
                      correct_scope_and_word=changed_group + swapped_mass * rescope,
                      only_true_group=pure_group, only_true_word=pure_exact,
                      permutation_bound=torch.stack((maximum, base[:, :, 1]), dim=-1))
        for name in ('stroke', 'uniform', 'rolled'):
            ordered = assign_weights_by_rank(native, native * patch[name][lo:hi])
            scores[name + '_rank'] = base + weighted(basis, ordered - native)
        assert all(torch.isfinite(score).all() for score in scores.values())
        for key, score in scores.items():
            all_scores.setdefault(key, []).append(score.cpu())
        if lo == 0:
            keep = slice(0, 16)
            fixtures = dict(native=native[keep].cpu(), direction=direction[keep].cpu(),
                            optimum=optimum[keep].cpu(), permutation=oracle[keep].cpu())
        if lo % 3072 == 0:
            print('DECOMPOSED', split, hi, len(sketches), flush=True)
    assert max(summary.values()) < 8e-6, summary
    evidence = dict(labels=labels, pairs=pair_ids, truth=truth, distinct=distinct, native_group_correct=torch.cat(group_prediction),
                    fixtures=fixtures, scores={key: torch.cat(parts) for key, parts in all_scores.items()})
    file = OUT / f'{split}-evidence.pt'
    torch.save(evidence, file)
    results = result_rows(evidence)
    baseline = full_rank['metrics']['conditional'][0].double()
    reordered = full_rank['metrics']['rank_only'][0].double()
    bound = dict(conditional_or_rank_only_mAP=float(torch.maximum(baseline, reordered).mean()),
                 conditional_mAP=float(baseline.mean()))
    row = dict(split=split, diagnostic_only=True, full_benchmark=False, training=False, gradients=False, augmentation=False,
               label_oracles=True, official_coverage=coverage, protocol=protocol, pair_sha256=pair_report['evidence_sha256'],
               full_rank_sha256=rank_report['evidence_sha256'], gallery_hashes_sha256=duplicate_report['whole_gallery_hashes_sha256'],
               prior_bounds=bound, model_sha256=rank_report['model_sha256'], evidence_sha256=sha(file),
               score_replay=summary, clip_replay=checks, results=results, seconds=time.monotonic() - start)
    path = OUT / f'{split}.json'
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(row, indent=2))
    temp.replace(path)
    print('COMPLETE', split, summary, bound, flush=True)


if __name__ == '__main__':
    for split in sys.argv[1:]:
        main(split)
