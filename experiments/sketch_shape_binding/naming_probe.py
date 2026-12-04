"""Test whether the measured shape identifies useful nouns before query synthesis."""
from pathlib import Path
import hashlib
import json
import sys

import torch
from torch.nn.functional import normalize

ROOT = Path('/kaggle/working/clip-rank')
PRIMARY = ROOT / 'sketch-shape-binding-v1'
DIAGNOSIS = ROOT / 'shape-lexical-diagnosis-v1'
sys.path.insert(0, str(PRIMARY))
sys.path.insert(0, str(ROOT / 'noun-role-contrast-v1'))
import reference_query as reference
from caption_encoder import CaptionEncoder, digest
from competition import sketch_logits
from run import load_assets
from shape_query import descriptor_differences


def read_words(base, sketches, cue, directions, scale):
    """Select nouns using the sketch alone. The gallery and utility table are unavailable here."""
    choices, shape_evidence = {}, []
    for lo in range(0, len(sketches), 128):
        raw = sketches[lo:lo + 128]
        a = cue[lo:lo + len(raw), None].to(raw.device)
        logits = sketch_logits(base, raw)
        half_odds = scale * (normalize(raw.double(), dim=-1) @ directions.T)
        normalizer = torch.logaddexp(half_odds, -half_odds)
        interaction = a * half_odds
        baseline = logits.topk(8).indices
        scores = {'baseline': logits, 'physical': logits + interaction - normalizer,
                  'opposite': logits - interaction - normalizer, 'neutral': logits - normalizer}
        for name, values in scores.items():
            choices.setdefault(name, []).append(values.topk(8).indices.cpu())
        shape_evidence.append(interaction.gather(1, baseline).cpu())
    return {k:torch.cat(v) for k,v in choices.items()}, torch.cat(shape_evidence)


def compare(choices, shape_evidence, labels, table):
    outcomes = {}
    for name, ids in choices.items():
        utility = table[labels[:, None], ids]
        outcomes[name] = dict(selected_singleton_AP=float(utility[:, 0].mean()),
                              best_available_singleton_AP=float(utility.amax(1).mean()),
                              changed_top1=int((ids[:, 0] != choices['baseline'][:, 0]).sum()))
    i, j = torch.triu_indices(8, 8, offset=1)
    utility = table[labels[:, None], choices['baseline']]
    difference = utility[:, i] - utility[:, j]
    direction = shape_evidence[:, i] - shape_evidence[:, j]
    weight = difference.abs()
    agreement = ((difference.sign() * direction.sign()) + 1) / 2
    den = weight.sum(1)
    usable = den > 0
    by_query = (agreement * weight).sum(1)[usable] / den[usable]
    cls = labels[usable].unique()
    macro = torch.stack([by_query[labels[usable] == c].mean() for c in cls])
    return dict(outcomes=outcomes, utility_weighted_concordance=float(by_query.mean()),
                concordance_class_macro=float(macro.mean()), comparable_queries=int(usable.sum()),
                comparable_classes=len(cls))


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    base, words, _, model, fingerprint = load_assets()
    enc = CaptionEncoder(model)
    source_dirs, _ = descriptor_differences(enc, words, 'sketch')
    scale = float(model.logit_scale.exp())
    manifest = json.loads((DIAGNOSIS/'input-manifest.json').read_text())
    diagnostic = json.loads((DIAGNOSIS/'diagnosis.json').read_text())
    out = {}
    for split in ('sketchy_1', 'sketchy_2', 'tuberlin'):
        feature, gallery, labels, _, coverage = reference.load_split(split)
        del gallery
        full = torch.load(PRIMARY/f'{split}-evidence.pt', weights_only=True, map_location='cpu')
        summary = json.loads((PRIMARY/f'{split}.json').read_text())
        assert hashlib.sha256((PRIMARY/f'{split}-evidence.pt').read_bytes()).hexdigest() == summary['evidence_sha256']
        assert summary['coverage'] == coverage
        choices, shape_evidence = read_words(base, feature, full['cue'], source_dirs, scale)
        assert torch.equal(choices['baseline'],full['ids'])
        # Evaluate only after all four rules have committed to their noun selections.
        table_path = DIAGNOSIS/f'{split}-table.pt'
        assert hashlib.sha256(table_path.read_bytes()).hexdigest() == manifest[split]['table']
        table = torch.load(table_path, weights_only=True, map_location='cpu')['word_class_ap'].double()
        result = compare(choices, shape_evidence, labels, table)
        previous = diagnostic[split]['cohorts']['all']['best_singleton_in_8_AP']
        assert abs(result['outcomes']['baseline']['best_available_singleton_AP'] - previous) < 1e-12
        out[split] = dict(queries=len(feature), pretrained_scale=scale, **result)
        print('COMPLETE_NAMING_DIAGNOSIS',split,flush=True)
    assert digest(model) == fingerprint
    temp = DIAGNOSIS/'naming.partial'
    temp.write_text(json.dumps(out, indent=2, allow_nan=False))
    temp.replace(DIAGNOSIS/'naming.json')


if __name__ == '__main__':
    main()
