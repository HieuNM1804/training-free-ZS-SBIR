"""Bound the opportunity from changing noun selection using archived singleton AP."""
from pathlib import Path
from types import SimpleNamespace
import hashlib
import json
import sys

import torch
from torch.nn.functional import normalize

ROOT = Path('/kaggle/working/clip-rank')
PRIMARY = ROOT / 'sketch-shape-binding-v1'
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'noun-role-contrast-v1'))
import reference_query as reference
from diagnostics import per_query_metrics


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@torch.inference_mode()
def run(split, atoms, words, source_hashes):
    measured = json.loads((PRIMARY / f'{split}.json').read_text())
    primary_data = PRIMARY / f'{split}-evidence.pt'
    assert measured['full_benchmark'] and measured['evidence_sha256'] == sha(primary_data)
    full = torch.load(primary_data, map_location='cpu', weights_only=True)
    previous_path = HERE / f'{split}-table.pt'
    assert sha(previous_path) == source_hashes[split]['table']
    previous = torch.load(previous_path, map_location='cpu', weights_only=True)
    history = json.loads((HERE / f'{split}-previous.json').read_text())
    assert sha(HERE / f'{split}-previous.json') == source_hashes[split]['report']
    assert history['metadata']['coverage'] == measured['coverage']
    assert history['metadata']['protocol'] == measured['protocol'] == reference.protocol()
    assert history['metadata']['constants_sha256'] == sha(reference.B / 'constants.pt')
    assert history['metadata']['words_sha256'] == sha(reference.B / 'words.json')
    assert previous['words'] == words
    classes = json.loads((ROOT / 'sketchy/classes.json').read_text())[split]
    assert previous['classes'] == classes
    table = previous['word_class_ap'].double()
    p_table = previous['word_class_precision'].double()
    assert table.shape == (len(classes), 601)
    _, photos, labels, photo_labels, coverage = reference.load_split(split)
    assert coverage == measured['coverage'] and labels.equal(full['labels'])
    # Replay predetermined dictionary positions and the retrieved best singleton for every class.
    cols = torch.tensor([0, 300, 600]).expand(len(classes), 3)
    cols = torch.cat([cols, table.argmax(1, keepdim=True)], dim=1)
    rows = torch.arange(len(classes))[:, None].expand_as(cols)
    ap, precision, _, _ = per_query_metrics()(atoms[cols.flatten()], photos, rows.flatten(), photo_labels, split)
    value_error = max(float((ap.double() - table[rows, cols].flatten()).abs().max()),
                      float((precision.double() - p_table[rows, cols].flatten()).abs().max()))
    assert value_error < 2e-5, (split, value_error)
    base = full['aps']['baseline'].double()
    ids = full['ids']
    within = table[labels[:, None], ids].amax(1)
    any_word = table.amax(1)[labels]
    inside_or_base = torch.maximum(within, base)
    all_or_base = torch.maximum(any_word, base)
    inside_gain = inside_or_base - base
    outside_gain = all_or_base - inside_or_base
    assert inside_gain.min() >= 0 and outside_gain.min() >= 0
    exact = full['truth']
    covered = exact >= 0
    top1 = (ids[:, 0] == exact)
    contains = (ids == exact[:, None]).any(1)
    cohorts = {'all': torch.ones_like(covered), 'exact_top1': top1,
               'exact_elsewhere_in_8': contains & ~top1, 'exact_in_dictionary_outside_8': covered & ~contains,
               'exact_absent_from_dictionary': ~covered}
    assert sum(int(v.sum()) for k, v in cohorts.items() if k != 'all') == len(base)
    summaries = {}
    for name, mask in cohorts.items():
        if not mask.any():
            summaries[name] = {'queries': 0}
            continue
        summaries[name] = {
            'queries': int(mask.sum()), 'baseline_AP': float(base[mask].mean()),
            'best_singleton_in_8_AP': float(within[mask].mean()),
            'best_singleton_in_601_AP': float(any_word[mask].mean()),
            'recoverable_by_inside_choice': float(inside_gain[mask].mean()),
            'additional_from_outside': float(outside_gain[mask].mean()),
            'beyond_any_singleton_or_baseline': float(1 - all_or_base[mask].mean()),
        }
    return dict(split=split, diagnostic_only=True, uses_labels=True, eligible_method=False,
                inputs={'primary_evidence': sha(primary_data), 'archived_singletons': sha(previous_path)},
                gallery=len(photos), full_query_count=len(labels), cohorts=summaries,
                direct_metric_checks=cols.numel(), max_metric_replay_error=value_error,
                worst_mass_error=float((inside_gain + outside_gain + 1 - all_or_base - (1 - base)).abs().max()))


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    data = torch.load(reference.B / 'constants.pt', map_location='cuda', weights_only=True)
    base = SimpleNamespace(**{k: data[k].double() for k in ('target', 'output_basis', 'output_scale')})
    atoms = normalize(((base.target @ base.output_basis) * base.output_scale) @ base.output_basis.T, dim=-1).float()
    words = json.loads((reference.B / 'words.json').read_text())
    sources = json.loads((HERE / 'input-manifest.json').read_text())
    summary = {split: run(split, atoms, words, sources) for split in ('sketchy_1','sketchy_2','tuberlin')}
    temp = HERE/'diagnosis.partial'
    temp.write_text(json.dumps(summary, indent=2, allow_nan=False))
    temp.replace(HERE/'diagnosis.json')
    for split, row in summary.items():
        print(split, row['cohorts']['all'])


if __name__ == '__main__':
    main()
