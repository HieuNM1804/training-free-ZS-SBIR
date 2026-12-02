"""Label-isolated observational audit; every reported result is a diagnostic."""
from pathlib import Path
import hashlib
import json
import os
import re
import sys
import time
import torch
from torch.utils.data import DataLoader
from torch.nn.functional import normalize

P = Path('/kaggle/working/clip-rank')
B = P / 'baseline-k8-sum-branch/package'
O = P / 'layer-evidence-v1'
sys.path.insert(0, str(B))
os.environ['SBIR_DATA_ROOT'] = str(P)
from native_clip import build_model
from image_data import Images
from ablation_protocol import protocol
from readout import LayerEvidence
from analysis import summarize


def digest(model):
    h = hashlib.sha256()
    for parameter in model.parameters():
        h.update(parameter.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def samples(split, role, count):
    """Split membership is loader metadata; hash sampling never uses performance."""
    dataset = 'tuberlin' if split == 'tuberlin' else 'sketchy'
    source = Path('/kaggle/input/datasets/b20dccn616nguynhutun') / dataset
    if dataset == 'sketchy':
        source = source / 'Sketchy'
    classes = json.loads((P / 'sketchy/classes.json').read_text())[split]
    files = sorted(f for c in classes for f in (source / role / c).iterdir() if f.is_file())
    canonical = lambda f: str(P / dataset / 'input' / f.relative_to(source))
    files = sorted(files, key=lambda f: hashlib.sha256(canonical(f).encode()).hexdigest())[:count]
    return [str(f) for f in files], [canonical(f) for f in files]


def exact_names(paths, words):
    canonical = lambda s: re.sub('[^a-z0-9]', '', s.lower())
    lookup = {}
    for i, word in enumerate(words):
        lookup.setdefault(canonical(word), []).append(i)
    return torch.tensor([lookup.get(canonical(Path(p).parent.name), [-1])[0] for p in paths], device='cuda')


@torch.inference_mode()
def main(split, role, count=1024, tag=''):
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    started = time.time()
    O.mkdir(exist_ok=True)
    config = json.loads((B / 'config.json').read_text())
    official = protocol()
    path = B / 'raw-text-bank.pt'
    assert hashlib.sha256(path.read_bytes()).hexdigest() == config['assets']['raw-text-bank.pt']
    bank = torch.load(path, weights_only=True, map_location='cuda')
    assert set(bank) >= {'source', 'target'}
    words = json.loads((B / 'words.json').read_text())
    banks = {'sketch_prompt': normalize(bank['source'].float(), dim=-1),
             'photo_prompt': normalize(bank['target'].float(), dim=-1)}
    assert all(t.shape == (601, 512) for t in banks.values())
    files, canonical_paths = samples(split, role, count)
    checkpoint = '/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt'
    jit = torch.jit.load(checkpoint, map_location='cpu')
    model = build_model(jit.state_dict()).float().cuda().eval().requires_grad_(False)
    del jit
    expected = config['clip_parameter_sha256']
    assert digest(model) == expected
    reader = LayerEvidence(model)
    evidence = {key: [] for key in ['native', 'token_statistics', 'blank_fraction']}
    diagnostics = {name: {} for name in banks}
    errors = dict(decomposition=0., attention=0., spatial_margin=0.)
    indices = exact_names(canonical_paths, words)
    # The only label-dependent operation follows the native forward pass below.
    for batch_index, pixels in enumerate(DataLoader(Images(files), batch_size=32, num_workers=2, shuffle=False)):
        native = reader(pixels.cuda())
        n = len(pixels)
        ids = indices[32 * batch_index:32 * batch_index + n]
        for key in evidence:
            evidence[key].append(native[key].cpu())
        errors['decomposition'] = max(errors['decomposition'], native['decomposition_error'])
        errors['attention'] = max(errors['attention'], native['attention_reconstruction_error'])
        for name, text in banks.items():
            scores = native['native'] @ text.T
            valid = ids >= 0
            rows = torch.arange(n, device='cuda')
            wrong_scores = scores.clone()
            wrong_scores[rows, ids.clamp_min(0)] = -torch.inf
            wrong = wrong_scores.argmax(-1)
            direction = text[ids.clamp_min(0)] - text[wrong]
            margin = (native['native'] * direction).sum(-1)
            component_margin = torch.einsum('bcd,bd->bc', native['components'], direction)
            assert float((margin - component_margin.sum(-1)).abs().max()) < 3e-6
            layer_scores = native['intermediate'] @ text.T
            correct_score = layer_scores.gather(2, ids.clamp_min(0)[:, None, None].expand(-1, 12, 1))
            ranks = (layer_scores > correct_score).sum(-1)
            spatial = reader.spatial_margin(direction, component_margin[:, 1:25:2])
            errors['spatial_margin'] = max(errors['spatial_margin'], spatial['spatial_margin_error'])
            row = dict(covered=valid, final_correct=scores.argmax(-1) == ids,
                       final_top8=(scores.topk(8).indices == ids[:, None]).any(-1),
                       correct_word_id=ids, strongest_wrong_id=wrong, final_margin=margin,
                       component_margin=component_margin, layer_rank=ranks,
                       spatial_margin=spatial['spatial'], head_margin=spatial['heads'],
                       blank_attention=spatial['blank_attention'])
            for key, value in row.items():
                diagnostics[name].setdefault(key, []).append(value.cpu())
        if batch_index % 8 == 0:
            print(json.dumps(dict(split=split, role=role, batch=batch_index, total=len(files),
                                  seconds=time.time() - started, errors=errors)), flush=True)
    reader.close()
    assert digest(model) == expected
    assert not torch.is_grad_enabled() and all(p.grad is None and not p.requires_grad for p in model.parameters())
    evidence = {key: torch.cat(values) for key, values in evidence.items()}
    evidence.update({name: {key: torch.cat(values) for key, values in row.items()} for name, row in diagnostics.items()})
    evidence.update(paths=canonical_paths, component_names=reader.component_names)
    output_name = split + '-' + role + tag
    destination = O / (output_name + '.pt')
    torch.save(evidence, destination)
    report = summarize(evidence)
    report.update(split=split, role=role, diagnostic_only=True, full_benchmark=False,
                  sample_count=len(files), sampling='lowest canonical-path SHA256',
                  sample_paths_sha256=hashlib.sha256('\n'.join(canonical_paths).encode()).hexdigest(),
                  errors=errors, parameter_sha256=expected, protocol=official,
                  evidence_sha256=hashlib.sha256(destination.read_bytes()).hexdigest(),
                  training=False, gradients=False, augmentation=False,
                  labels_only_in_diagnostic_evaluation=True, parameters_selected_on_unseen=False,
                  seconds=time.time() - started)
    (O / (output_name + '.json')).write_text(json.dumps(report, indent=2))
    print('COMPLETE', output_name, json.dumps(report), flush=True)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 1024,
         sys.argv[4] if len(sys.argv) > 4 else '')
