"""Check whether words aligned to drawn regions can repair the sketch posterior."""
import json
from pathlib import Path
import sys
import time

import torch
from torch.nn.functional import normalize
from torch.utils.data import DataLoader

from contour_name_audit import exact_names
from image_data import Images
from semantic_contour import luminance
from semantic_contour_audit import (
    ANCHORS, CHECKPOINT, Contribution, build_model, entropy, entropy_matched_posterior, load_assets,
    official_paths, parameter_digest, reference, sha, sketch_logits,
)


OUT = Path(__file__).resolve().parent
PRIOR = reference.P / 'semantic-contour-v1'


def stroke_weights(pixels):
    gray = luminance(pixels)
    ink = (1 - gray).reshape(-1, 7, 32, 7, 32).mean((2, 4)).reshape(-1, 49)
    total = ink.sum(-1, keepdim=True)
    return torch.where(total > 0, ink / torch.where(total > 0, total, 1.), 1. / 49)


def condition(native, uniform, stroke, rolled):
    discoveries = dict(native=native, stroke_enrichment=native * stroke / uniform, stroke_only=stroke,
                       absolute_local_support=native * stroke, rolled_enrichment=native * rolled / uniform)
    return {name: mass / mass.sum(-1, keepdim=True) for name, mass in discoveries.items()}


def read_sketches(paths, frozen, text, scale, model):
    loader = DataLoader(Images(paths), batch_size=48, shuffle=False, num_workers=2)
    reader = Contribution(model)
    captured = {}
    offset = 0
    checks = dict(native=0., attention=0.)
    try:
        for images in loader:
            images = images.cuda()
            features, _, patch_trace, _, replay = reader.read(images)
            until = offset + len(images)
            checks['native'] = max(checks['native'], float((features - frozen[offset:until]).abs().max()))
            checks['attention'] = max(checks['attention'], replay)
            weights = stroke_weights(images)
            post = (scale * (patch_trace @ text.T)).softmax(-1)
            for name, values in (('uniform', post.mean(1)), ('stroke', (weights[:, None] @ post).squeeze(1)),
                                 ('rolled', (weights.roll(16, dims=-1)[:, None] @ post).squeeze(1)),
                                 ('effective_cells', weights.square().sum(-1).reciprocal())):
                captured.setdefault(name, []).append(values)
            offset = until
    finally:
        reader.close()
    assert offset == len(paths) and max(checks.values()) < 1e-5
    return {name: torch.cat(parts) for name, parts in captured.items()}, checks


def lexical_rows(scores, truth, labels):
    covered = truth >= 0
    y = truth[covered]
    label = labels[covered]
    rows, traces = {}, {}
    for name, posterior in scores.items():
        x = posterior[covered]
        selected = x.gather(-1, y[:, None])
        double_rank = 2 * (x > selected).sum(-1) + (x == selected).sum(-1) + 1
        traces[name] = dict(double_rank=double_rank.cpu(), top=posterior.argmax(-1).cpu())
    correct = traces['native']['top'][covered] == y
    cohorts = dict(covered=torch.ones_like(correct), native_wrong=~correct, native_correct=correct)
    for cohort, mask in cohorts.items():
        groups = [mask & (label == c) for c in label[mask].unique()]
        rows[cohort] = dict(queries=int(mask.sum()), classes=len(groups), comparisons={})
        for name, value in traces.items():
            ranks = value['double_rank']
            score = (2 * ANCHORS - ranks).double() / (2 * (ANCHORS - 1))
            top = value['top'][covered] == y
            report = {
                'percentile': torch.stack([score[g].mean() for g in groups]),
                'top1': torch.stack([top[g].double().mean() for g in groups]),
                'top8': torch.stack([(ranks[g] <= 16).double().mean() for g in groups]),
            }
            rows[cohort]['comparisons'][name] = {k: float(v.mean()) for k, v in report.items()}
    return rows, traces


def pair_rows(scores, labels, reference_score):
    def results(v):
        distance = v[..., 0] - v[..., 1]
        tolerance = 32 * torch.finfo(torch.float64).eps * v.abs().amax(-1)
        return distance > tolerance, distance.abs() <= tolerance

    base_wins, _ = results(reference_score)
    rows = {}
    for by_pair, family in enumerate(('hard', 'coarse_matched')):
        group = [labels == y for y in labels.unique()]
        outcome = {}
        for name, score in scores.items():
            win, ties = results(score[:, by_pair])
            baseline = base_wins[:, by_pair]
            outcome[name] = dict(class_macro_win=float(torch.stack([win[m].double().mean() for m in group]).mean()),
                                 ties=int(ties.sum()), repairs=int((win & ~baseline).sum()),
                                 harms=int((~win & baseline).sum()))
        rows[family] = outcome
    return rows


@torch.inference_mode()
def main(split):
    start = time.monotonic()
    before = json.loads((PRIOR / f'{split}.json').read_text())
    prior_path = PRIOR / f'{split}-evidence.pt'
    assert sha(prior_path) == before['evidence_sha256']
    prior = torch.load(prior_path, weights_only=True, map_location='cpu')
    catalog, bank, constants = load_assets()
    torch.backends.cudnn.allow_tf32 = False
    config = json.loads((reference.B / 'config.json').read_text())
    sketches, photos, labels, photo_labels, coverage = reference.load_split(split)
    protocol = reference.protocol()
    assert coverage == before['coverage'] and protocol == before['protocol']
    assert config['clip_parameter_sha256'] == before['model_sha256']
    assert catalog['text_bank_sha256'] == before['catalog_sha256']
    index, pairs, gold_labels = prior['index'], prior['pairs'], prior['labels']
    assert labels[index].equal(gold_labels)
    assert (photo_labels[pairs[:, :, 0]] == gold_labels[:, None]).all()
    assert (photo_labels[pairs[:, :, 1]] != gold_labels[:, None]).all()
    paths = official_paths(split, coverage)
    query = sketches[index]
    source, target = bank['source'][:ANCHORS], bank['target'][:ANCHORS]
    native, _ = entropy_matched_posterior(normalize(query.double(), dim=-1) @ source.T,
                                         entropy(sketch_logits(constants, query)), bank['photo_scale'])
    checkpoint = torch.jit.load(str(CHECKPOINT), map_location='cpu')
    model = build_model(checkpoint.state_dict()).float().cuda().eval().requires_grad_(False)
    del checkpoint
    assert parameter_digest(model) == before['model_sha256']
    local, checks = read_sketches([paths['sketch'][i] for i in index.tolist()], query,
                                 source, bank['photo_scale'], model)
    assert all(v.grad is None and not v.requires_grad for v in model.parameters())
    assert parameter_digest(model) == before['model_sha256']
    scores = condition(native, local['uniform'], local['stroke'], local['rolled'])
    neutral = condition(native[:8], local['uniform'][:8], local['uniform'][:8], local['uniform'][:8])
    neutral_error = float((neutral['stroke_enrichment'] - native[:8]).abs().max())
    batched = condition(native[:1], local['uniform'][:1], local['stroke'][:1], local['rolled'][:1])
    pair_independence_error = max(float((v - scores[name][:1]).abs().max()) for name, v in batched.items())
    checks.update(neutral=neutral_error, batched=pair_independence_error)
    assert max(neutral_error, pair_independence_error) < 1e-12

    keys, slot = pairs.unique(return_inverse=True)
    photo_post = (bank['photo_scale'] * (normalize(photos[keys].double(), dim=-1) @ target.T)).softmax(-1)
    pair_scores = {name: (posterior[:, None, None] * photo_post[slot]).sum(-1).cpu()
                   for name, posterior in scores.items()}

    # Names enter only after every sketch and pair score is fixed.
    words_path = reference.B / 'words.json'
    assert sha(words_path) == config['assets']['words.json']
    words = json.loads(words_path.read_text())
    classes = json.loads((reference.P / 'sketchy/classes.json').read_text())[split]
    truth = exact_names(words, classes)[gold_labels]
    responses, traces = lexical_rows({k: v.cpu() for k, v in scores.items()}, truth, gold_labels)
    ranked = pair_rows(pair_scores, gold_labels, pair_scores['native'])
    evidence = OUT / f'{split}-evidence.pt'
    torch.save(dict(index=index, labels=gold_labels, pairs=pairs, truth=truth, word_traces=traces,
                    scores=pair_scores, effective_cells=local['effective_cells'].cpu()), evidence)
    wrong = responses['native_wrong']['comparisons']
    accuracy = ranked['hard']
    passes = all(wrong['stroke_enrichment']['percentile'] > wrong[key]['percentile']
                 and accuracy['stroke_enrichment']['class_macro_win'] > accuracy[key]['class_macro_win']
                 for key in ('native', 'rolled_enrichment'))
    report = dict(split=split, diagnostic_only=True, full_benchmark=False, training=False, gradients=False,
                  augmentation=False, ground_truth_used_for_scoring=False, coverage=coverage, protocol=protocol,
                  model_sha256=before['model_sha256'], catalog_sha256=before['catalog_sha256'],
                  prior_evidence_sha256=before['evidence_sha256'], evidence_sha256=sha(evidence),
                  lexical=responses, pairs=ranked, checks=checks, gate_passed=passes,
                  mean_effective_ink_cells=float(local['effective_cells'].mean()), seconds=time.monotonic() - start)
    target_file = OUT / f'{split}.json'
    temp = target_file.with_suffix('.json.tmp')
    temp.write_text(json.dumps(report, indent=2))
    temp.replace(target_file)
    print('COMPLETE', split, 'native wrong', wrong, 'hard pairs', accuracy, 'gate', passes, flush=True)


if __name__ == '__main__':
    for split in sys.argv[1:]:
        main(split)
