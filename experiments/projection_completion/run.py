"""Independent preprojection text completion, evaluated on the original full galleries."""
from pathlib import Path
import hashlib, json, os, sys, time
import torch
from torch.utils.data import DataLoader
from torch.nn.functional import normalize
P = Path('/kaggle/working/clip-rank'); B = P / 'baseline-k8-sum-branch/package'; O = P / 'projection-completion-v1'
sys.path.insert(0, str(B)); os.environ['SBIR_DATA_ROOT'] = str(P)
from native_clip import build_model
from image_data import Images
from original_data import load_split
from ablation_protocol import protocol
from native_posterior import NativePosterior
from diagnostics import per_query_metrics
from projection_geometry import Completion


def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def digest(model):
    h = hashlib.sha256()
    for p in model.parameters(): h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def gallery_paths(split):
    root = P / ('tuberlin' if split == 'tuberlin' else 'sketchy')
    classes = json.loads((P / 'sketchy/classes.json').read_text())[split]
    known = {}
    for worker in [0, 1]:
        r = json.loads((root / f'original-worker-{worker}.json').read_text())
        assert not r['augmentation'] and not r['training'] and not r['gradients']
        known.update({(v['role'], v['shard']): v['sha256'] for v in r['rows']})
    paths, features = [], []
    for shard in range(4):
        p = root / f'tu-photo-{shard}.pt'; assert sha(p) == known['photo', shard]
        names, values, extra = torch.load(p, weights_only=True, map_location='cpu'); assert extra is None
        selected = [i for i, name in enumerate(names) if Path(name).parent.name in classes]
        paths.extend(names[i] for i in selected); features.append(values[selected])
    expected = {str(p) for c in classes for p in (root / 'input/photo' / c).iterdir() if p.is_file()}
    assert len(paths) == len(set(paths)) and set(paths) == expected
    return paths, torch.cat(features)


@torch.inference_mode()
def extract(model, paths, reference, batch_size, exact, split, role):
    captured = {}; hidden = []; max_error = 0.; order_error = 0.
    handle = model.visual.ln_post.register_forward_hook(lambda m, a, out: captured.update(value=out))
    for batch, pixels in enumerate(DataLoader(Images(paths), batch_size=batch_size, num_workers=2, shuffle=False)):
        pixels = pixels.cuda(); raw = model.encode_image(pixels); native = normalize(raw, dim=-1)
        value = captured['value'].clone(); prior = reference[batch * batch_size:batch * batch_size + len(pixels)]
        error = float((native.cpu() - prior).abs().max()); max_error = max(max_error, error)
        assert error < 3e-6, (split, role, batch, error)
        if exact: assert torch.equal(native.cpu(), prior)
        if batch == 0:
            model.encode_image(pixels.flip(0)); order_error = float((value - captured['value'].flip(0)).abs().max())
            assert order_error < 3e-6
        hidden.append(value.cpu())
        if batch % 32 == 0: print('EXTRACT', split, role, batch * batch_size, len(paths), flush=True)
    handle.remove()
    return torch.cat(hidden), dict(native_replay=max_error, hidden_order=order_error)


@torch.inference_mode()
def main(split):
    start = time.time(); torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    official = protocol(); config = json.loads((B / 'config.json').read_text()); expected = config['clip_parameter_sha256']
    for name in ['constants.pt', 'raw-text-bank.pt', 'words.json']: assert sha(B / name) == config['assets'][name]
    cached_path = P / 'layer-evidence-v1' / (split + '-sketch.pt')
    cached = torch.load(cached_path, weights_only=True, map_location='cpu'); assert len(cached['paths']) == 1024
    gp, gn = gallery_paths(split)
    ck = torch.jit.load('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt', map_location='cpu')
    model = build_model(ck.state_dict()).float().cuda().eval().requires_grad_(False); del ck
    assert digest(model) == expected; geometry = Completion(model.visual.proj)
    qh, qc = extract(model, cached['paths'], cached['native'], 32, True, split, 'sketch')
    gh, gc = extract(model, gp, gn, 128, False, split, 'photo')
    assert digest(model) == expected and all(p.grad is None and not p.requires_grad for p in model.parameters())
    assert not torch.is_grad_enabled(); del model
    bank = torch.load(B / 'raw-text-bank.pt', weights_only=True, map_location='cuda')
    bridge = NativePosterior(torch.load(B / 'constants.pt', weights_only=True, map_location='cuda'), bank['source'], 100.)
    text = bridge(cached['native'].cuda())
    queries, statistics, errors = geometry(qh.cuda(), text)
    first = torch.arange(17, device='cuda')
    singleton = [geometry(qh[i:i+1].cuda(), text[i:i+1])[0] for i in first.tolist()]
    reverse = geometry(qh[:17].flip(0).cuda(), text[:17].flip(0))[0]
    errors['singleton'] = max(float((torch.cat([v[k] for v in singleton]) - queries[k][:17]).abs().max()) for k in queries)
    errors['order'] = max(float((reverse[k].flip(0) - queries[k][:17]).abs().max()) for k in queries)
    assert errors['singleton'] < 1e-6 and errors['order'] < 1e-6
    gallery = geometry.gallery(gh.cuda())
    conditions = dict(native_posterior512=(text, gn.cuda()), native_visual512=(cached['native'].cuda(), gn.cuda()))
    conditions.update({k: (v, gallery['null' if k == 'null_only' else 'full']) for k, v in queries.items()})
    raw_path = O / (split + '-raw.pt')
    torch.save(dict(query_hidden=qh, gallery_hidden=gh, query_paths=cached['paths'], gallery_paths=gp,
                    projector=geometry.p.cpu(), inverse=geometry.inverse.cpu(), null_basis=geometry.null.cpu()), raw_path)
    # All inference representations now exist. Read labels solely for the official evaluator.
    _, canonical_g, ql, gl, coverage = load_split(split)
    assert torch.equal(canonical_g.cpu(), gn)
    assert hashlib.sha256('\n'.join(gp).encode()).hexdigest() == coverage['photo']['path_sha256']
    sample = torch.load(P / 'semantic-bottleneck-v1' / (split + '-ap.pt'), weights_only=True)
    assert sample['paths'] == cached['paths']; ql = ql[sample['indices']]
    metric = per_query_metrics(); rows = []; saved = {}
    for name, (query, candidates) in conditions.items():
        ap, precision, mk, pk = metric(query, candidates, ql, gl, split)
        saved[name] = dict(ap=ap, precision=precision); delta = ap - saved['native_posterior512']['ap']
        row = dict(condition=name, mAP=float(ap.mean()), precision=float(precision.mean()), map_k=mk, p_k=pk,
                   delta_native=float(delta.mean()), paired_se=float(delta.std() / len(ap) ** .5),
                   class_macro_delta=float(torch.stack([delta[ql == c].mean() for c in ql.unique()]).mean()))
        rows.append(row); print('RESULT', split, json.dumps(row), flush=True)
    delta_row = saved['text_preserve_null']['ap'] - saved['text_row_only']['ap']
    delta_rotate = saved['text_preserve_null']['ap'] - saved['text_rotated_null']['ap']
    summary = {k: dict(mean=float(v.mean()), min=float(v.min()), max=float(v.max())) for k, v in statistics.items()}
    gallery_null = gh.double().cuda() @ geometry.null
    summary['gallery_null_energy_fraction'] = dict(mean=float((gallery_null.square().sum(-1) / gh.double().cuda().square().sum(-1)).mean()))
    report = dict(split=split, queries=1024, gallery=len(gp), full_benchmark=False, diagnostic_only=True,
                  results=rows, primary_vs_row_only=float(delta_row.mean()), primary_vs_rotated=float(delta_rotate.mean()),
                  construction=geometry.construction, statistics=summary, geometry_errors=errors,
                  encoding_controls=dict(sketch=qc, photo=gc), parameter_sha256=expected, parameters_unchanged=True,
                  source_sha256={p.name:sha(p) for p in Path(__file__).parent.iterdir() if p.is_file()},
                  input_hashes=dict(sketch_cache=sha(cached_path), sample=sha(P/'semantic-bottleneck-v1'/(split+'-ap.pt')),
                                    constants=sha(B/'constants.pt'), text_bank=sha(B/'raw-text-bank.pt')),
                  raw_remote=dict(path=str(raw_path),sha256=sha(raw_path),bytes=raw_path.stat().st_size),
                  coverage=coverage,protocol=official,training=False,gradients=False,augmentation=False,ensemble=False,
                  inductive=True,labels_used_for_inference=False,parameters_selected_on_unseen=False,seconds=time.time()-start)
    (O/(split+'.json')).write_text(json.dumps(report,indent=2))
    torch.save(dict(results=saved,indices=sample['indices'],paths=cached['paths'],statistics={k:v.cpu() for k,v in statistics.items()}), O/(split+'-evidence.pt'))
    print('COMPLETE',split,flush=True)


if __name__ == '__main__': main(sys.argv[1])
