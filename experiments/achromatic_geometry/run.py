"""Run fixed paired color-removal diagnostics on Kaggle, without inference tuning."""
from pathlib import Path
import hashlib, json, os, re, sys, time
import torch
from torch.utils.data import DataLoader
from torch.nn.functional import normalize
P = Path('/kaggle/working/clip-rank'); B = P / 'baseline-k8-sum-branch/package'; O = P / 'achromatic-geometry-v1'
sys.path.insert(0, str(B)); os.environ['SBIR_DATA_ROOT'] = str(P)
from native_clip import build_model
from image_data import Images
from ablation_protocol import protocol
from reader import Reader, weight_geometry


def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def mean(x): return float(x.double().mean()) if x.numel() else None
def digest(model):
    h = hashlib.sha256()
    for p in model.parameters(): h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def photo_sample(split):
    root = P / ('tuberlin' if split == 'tuberlin' else 'sketchy')
    classes = json.loads((P / 'sketchy/classes.json').read_text())[split]
    known = {}
    for worker in [0, 1]:
        r = json.loads((root / f'original-worker-{worker}.json').read_text())
        assert not r['augmentation'] and not r['training'] and not r['gradients']
        known.update({(v['role'], v['shard']): v['sha256'] for v in r['rows']})
    paths, features, hashes = [], [], {}
    for shard in range(4):
        p = root / f'tu-photo-{shard}.pt'; hashes[p.name] = sha(p); assert hashes[p.name] == known['photo', shard]
        names, values, extra = torch.load(p, weights_only=True, map_location='cpu'); assert extra is None
        selected = [i for i, name in enumerate(names) if Path(name).parent.name in classes]
        paths.extend(names[i] for i in selected); features.append(values[selected])
    features = torch.cat(features)
    assert len(paths) == len(set(paths))
    expected = {str(p) for c in classes for p in (root / 'input/photo' / c).iterdir() if p.is_file()}
    assert set(paths) == expected
    def key(i):
        p = Path(paths[i]); return hashlib.sha256(('/'.join(p.parts[-3:])).encode()).hexdigest()
    indices = sorted(range(len(paths)), key=key)[:1024]
    return [paths[i] for i in indices], features[indices], dict(shards=hashes, total=len(paths), indices=indices,
            full_path_sha256=hashlib.sha256('\n'.join(paths).encode()).hexdigest())


@torch.inference_mode()
def main(split):
    start = time.time(); torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    old_path = P / 'layer-evidence-v1' / (split + '-sketch.pt')
    old = torch.load(old_path, weights_only=True, map_location='cpu')
    photo_paths, photo_features, photo_manifest = photo_sample(split)
    config = json.loads((B / 'config.json').read_text())
    assert sha(B / 'raw-text-bank.pt') == config['assets']['raw-text-bank.pt']
    assert sha(B / 'words.json') == config['assets']['words.json']
    raw = torch.load(B / 'raw-text-bank.pt', weights_only=True, map_location='cuda')
    banks = {k: raw[k].double() for k in ['source', 'target']}
    ck = torch.jit.load('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt', map_location='cpu')
    model = build_model(ck.state_dict()).float().cuda().eval().requires_grad_(False); del ck
    expected = config['clip_parameter_sha256']; assert digest(model) == expected
    geometry = weight_geometry(model); reader = Reader(model)
    results = {}; errors = {}
    for domain, paths, reference in [('sketch', old['paths'], old['native']), ('photo', photo_paths, photo_features)]:
        assert len(paths) == 1024
        values, signals = {}, {}
        for batch, pixels in enumerate(DataLoader(Images(paths), batch_size=32, num_workers=2, shuffle=False)):
            pixels = pixels.cuda(); feature, signal, checks = reader(pixels)
            prior = reference[batch * 32:batch * 32 + len(pixels)]
            replay_error = float((feature['native'].cpu() - prior).abs().max())
            checks['native_replay'] = replay_error
            assert replay_error < 3e-6
            if domain == 'sketch': assert torch.equal(feature['native'].cpu(), prior)
            if batch == 0:
                reversed_features, reversed_signals, _ = reader(pixels.flip(0))
                checks['order_features'] = max(float((feature[k] - v.flip(0)).abs().max()) for k, v in reversed_features.items())
                checks['order_signals'] = max(float((signal[k] - v.flip(0)).abs().max()) for k, v in reversed_signals.items())
                assert checks['order_features'] < 3e-6 and checks['order_signals'] < 3e-6
            for k, v in feature.items(): values.setdefault(k, []).append(v.cpu())
            for k, v in signal.items(): signals.setdefault(k, []).append(v.cpu())
            for k, v in checks.items(): errors[domain + '_' + k] = max(errors.get(domain + '_' + k, 0.), v)
            if batch % 8 == 0: print('BATCH', split, domain, batch, round(time.time() - start, 1), flush=True)
        values = {k: torch.cat(v) for k, v in values.items()}; signals = {k: torch.cat(v) for k, v in signals.items()}
        predictions = {condition + '_' + bank: (normalize(x.cuda().double(), dim=-1) @ text.T).topk(8, dim=-1).indices.cpu()
                       for condition, x in values.items() for bank, text in banks.items()}
        results[domain] = dict(paths=paths, features=values, signals=signals, predictions=predictions)
    reader.close(); assert digest(model) == expected
    assert all(not p.requires_grad and p.grad is None for p in model.parameters()) and not torch.is_grad_enabled()
    # Both domains' predictions and state observables are fixed before diagnostic names enter analysis.
    words = json.loads((B / 'words.json').read_text()); canon = lambda s: re.sub('[^a-z0-9]', '', s.lower())
    lookup = {canon(w): i for i, w in enumerate(words)}
    report = {}
    for domain, result in results.items():
        names = [Path(p).parent.name for p in result['paths']]
        truth = torch.tensor([lookup.get(canon(c), -1) for c in names]); covered = truth >= 0
        result['truth'] = truth; rows = {}
        for name, ids in result['predictions'].items():
            bank = name.rsplit('_', 1)[1]; native = result['predictions']['native_' + bank][:, 0] == truth
            correct = ids[:, 0] == truth
            rows[name] = dict(covered_count=int(covered.sum()), top1=mean(correct[covered]),
                              top8=mean((ids[covered] == truth[covered, None]).any(-1)),
                              corrected=int((correct & ~native & covered).sum()), broken=int((~correct & native & covered).sum()),
                              classes={c: dict(count=names.count(c), top1=mean(correct[torch.tensor([n == c for n in names])]),
                                                covered=lookup.get(canon(c), -1) >= 0) for c in sorted(set(names))})
        native_correct = result['predictions']['native_target'][:, 0] == truth
        signal_summary = {k: dict(mean=mean(v), native_target_correct=mean(v[covered & native_correct]),
                                  native_target_wrong=mean(v[covered & ~native_correct])) for k, v in result['signals'].items()}
        report[domain] = dict(recognition=rows, signals=signal_summary,
                             path_sha256=hashlib.sha256('\n'.join(result['paths']).encode()).hexdigest())
    shared = sorted(set(Path(p).parent.name for p in results['sketch']['paths']) & set(Path(p).parent.name for p in photo_paths))
    shared = [c for c in shared if lookup.get(canon(c), -1) >= 0]
    macro = {domain: {name: sum(row['classes'][c]['top1'] for c in shared) / len(shared)
                      for name, row in value['recognition'].items()} for domain, value in report.items()}
    artifact = O / (split + '-raw.pt'); torch.save(results, artifact)
    compact = {domain: {k: v for k, v in result.items() if k != 'features'} for domain, result in results.items()}
    torch.save(compact, O / (split + '-evidence.pt'))
    output = dict(split=split,diagnostic_only=True,full_benchmark=False,sample_size_per_domain=1024,
                  results=report, shared_covered_classes=shared, equal_shared_class_top1=macro, weight_geometry=geometry,
                  errors=errors, parameter_sha256=expected, frozen_parameters_unchanged=True,
                  input_provenance=dict(sketch_cache_sha256=sha(old_path), photo_sample=photo_manifest,
                                        text_bank_sha256=sha(B/'raw-text-bank.pt'), words_sha256=sha(B/'words.json')),
                  raw_remote=dict(path=str(artifact),sha256=sha(artifact),bytes=artifact.stat().st_size),
                  training=False,gradients=False,augmentation_averaging=False,ensemble=False,
                  diagnostic_image_intervention=True,protocol=protocol(),seconds=time.time()-start)
    (O/(split+'.json')).write_text(json.dumps(output,indent=2))
    print('RESULT',split,json.dumps(macro),flush=True);print('GEOMETRY',split,json.dumps(geometry),flush=True)


if __name__ == '__main__': main(sys.argv[1])
