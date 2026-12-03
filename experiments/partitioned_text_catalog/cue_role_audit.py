"""Probe shape and texture text roles on the frozen hard retrieval pairs."""
from pathlib import Path
import hashlib
import json
import re
import sys

import torch
from torch.nn.functional import normalize

import reference_query as reference
from native_clip import build_model


OUT = Path(__file__).resolve().parent
CATALOG = reference.P / 'partitioned-text-catalog-v1'
PAIRS = reference.P / 'fine-word-identity-v1'
CHECKPOINT = Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt')
TEMPLATES = {'neutral': 'a view showing a {}.',
             'shape': 'a view showing the shape of a {}.',
             'texture': 'a view showing the texture of a {}.'}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cue_residual(banks):
    shape_change = banks['shape'] - banks['texture']
    shape_change -= shape_change.mean(0)
    neutral = banks['neutral']
    return shape_change - (shape_change * neutral).sum(-1, keepdim=True) * neutral


def readout(words, config):
    sys.path.insert(0, str(CATALOG))
    from caption_encoder import CaptionEncoder, digest

    checkpoint = torch.jit.load(str(CHECKPOINT), map_location='cpu')
    model = build_model(checkpoint.state_dict()).float().cuda().eval().requires_grad_(False)
    del checkpoint
    assert digest(model) == config['clip_parameter_sha256']
    encoder = CaptionEncoder(model)
    raw_path = reference.B / 'raw-text-bank.pt'
    assert sha(raw_path) == config['assets']['raw-text-bank.pt']
    raw = torch.load(raw_path, map_location='cuda', weights_only=True)
    banks = {name: normalize(encoder.encode([template.format(word) for word in words]).cuda().double(), dim=-1)
             for name, template in TEMPLATES.items()}
    residual = cue_residual(banks)
    assert (residual.norm(dim=-1) > 0).all()
    orthogonality_error = float((residual * banks['neutral']).sum(-1).abs().max())
    assert encoder.truncated == 0 and orthogonality_error < 1e-12
    assert digest(model) == config['clip_parameter_sha256']
    assert all(p.grad is None and not p.requires_grad for p in model.parameters())
    permutation = torch.randperm(len(words), generator=torch.Generator().manual_seed(20261204))
    banks['residual'] = normalize(residual, dim=-1)
    banks['permuted_residual'] = banks['residual'][permutation]
    fixed = dict(sketch=normalize(raw['source'].double(), dim=-1), photo=normalize(raw['target'].double(), dim=-1))
    return fixed, banks, orthogonality_error, permutation


def exact_names(words, split):
    def canonical(word):
        return re.sub('[^a-z0-9]', '', word.lower())

    mapping = {}
    for index, word in enumerate(words):
        mapping.setdefault(canonical(word), []).append(index)
    names = json.loads((reference.P / 'sketchy/classes.json').read_text())[split]
    matches = [mapping.get(canonical(word), []) for word in names]
    return torch.tensor([ids[0] if len(ids) == 1 else -1 for ids in matches])


def summarize(margins, labels, cases):
    output = {}
    for name, mask in cases.items():
        classes = labels[mask].unique()
        row = dict(queries=int(mask.sum()), classes=len(classes))
        for mode, value in margins.items():
            if len(classes):
                macro = torch.stack([(value[mask & (labels == i)] > 0).double().mean() for i in classes])
                row[mode] = dict(class_macro_win=float(macro.mean()), mean_margin=float(value[mask].mean()))
        output[name] = row
    return output


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    official = reference.protocol()
    config = json.loads((reference.B / 'config.json').read_text())
    words_path = reference.B / 'words.json'
    assert sha(words_path) == config['assets']['words.json']
    words = json.loads(words_path.read_text())
    assert len(words) == 601
    fixed, cue_banks, orthogonality_error, permutation = readout(words, config)
    all_rows = {}
    for split in ('sketchy_1', 'sketchy_2', 'tuberlin'):
        sketches, gallery, labels, gallery_labels, coverage = reference.load_split(split)
        pair_info = json.loads((PAIRS / f'{split}.json').read_text())
        path = PAIRS / f'{split}-evidence.pt'
        assert sha(path) == pair_info['evidence_sha256'] and coverage == pair_info['coverage']
        evidence = torch.load(path, map_location='cpu', weights_only=True)
        assert evidence['labels'].equal(labels)
        records = evidence['pair_records']
        positive, negative = records['pairs'][:, 0].T
        assert gallery_labels[positive].equal(labels) and (gallery_labels[negative] != labels).all()
        canonical = exact_names(words, split)
        correct = canonical[labels]
        rival = canonical[gallery_labels[negative]]
        covered = correct >= 0
        total = records['scores']['conditional'][:, 0, 0] - records['scores']['conditional'][:, 0, 1]
        coarse = records['scores']['neutral_identity'][:, 0, 0] - records['scores']['neutral_identity'][:, 0, 1]
        wrong = total <= 0
        two_negative = wrong & (coarse <= 0) & ((total - coarse) <= 0)
        eligible = dict(photo=covered, sketch=covered & (rival >= 0))
        photo_delta = normalize(gallery[positive].double(), dim=-1) - normalize(gallery[negative].double(), dim=-1)
        sketches = normalize(sketches.double(), dim=-1)
        current_indices = correct.clamp_min(0).cuda()
        rival_indices = rival.clamp_min(0).cuda()
        values = {'photo': {}, 'sketch': {}}
        for name in ('native', *cue_banks):
            bank = fixed['photo'] if name == 'native' else cue_banks[name]
            values['photo'][name] = (photo_delta * bank[current_indices]).sum(-1).cpu()
            bank = fixed['sketch'] if name == 'native' else cue_banks[name]
            values['sketch'][name] = (sketches * (bank[current_indices] - bank[rival_indices])).sum(-1).cpu()
        split_rows = {}
        for side, mask in eligible.items():
            cases = dict(all_covered=mask, current_wrong=mask & wrong, both_terms_wrong=mask & two_negative)
            split_rows[side] = summarize(values[side], labels, cases)
        epath = OUT / f'{split}-evidence.pt'
        torch.save(dict(margins=values, labels=labels, eligible=eligible, wrong=wrong, two_negative=two_negative,
                        pairs=records['pairs'][:, 0], residual_permutation=permutation), epath)
        split_rows.update(evidence_sha256=sha(epath), coverage=coverage, fixed_pair_source=pair_info['evidence_sha256'])
        all_rows[split] = split_rows
        print('COMPLETE', split, flush=True)
    result = dict(orthogonality_error=orthogonality_error, protocol=official, templates=TEMPLATES,
                  diagnostics_only=True, training=False, gradients=False, augmentation=False, results=all_rows)
    (OUT / 'summary.json').write_text(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
