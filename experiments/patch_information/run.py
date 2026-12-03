"""Encode all fixed arms before using evaluation labels; Kaggle only."""
from pathlib import Path
import hashlib, json, os, re, sys, time
import torch
from torch.utils.data import DataLoader
from torch.nn.functional import normalize
P = Path('/kaggle/working/clip-rank'); B = P/'baseline-k8-sum-branch/package'; O = P/'patch-information-v1'
sys.path.insert(0, str(B)); os.environ['SBIR_DATA_ROOT'] = str(P)
from native_clip import build_model
from image_data import Images
from original_data import load_split
from ablation_protocol import protocol
from native_posterior import NativePosterior
from diagnostics import per_query_metrics
from sampling import photo_sample
from reader import Reader


def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def mean(x): return float(x.double().mean()) if x.numel() else None
def digest(model):
    h = hashlib.sha256()
    for p in model.parameters(): h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()


@torch.inference_mode()
def main(split):
    start = time.time(); torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    config = json.loads((B/'config.json').read_text()); expected = config['clip_parameter_sha256']
    for name in ['raw-text-bank.pt', 'constants.pt', 'words.json']:
        assert sha(B/name) == config['assets'][name]
    cached_path = P/'layer-evidence-v1'/(split+'-sketch.pt')
    cached = torch.load(cached_path, weights_only=True, map_location='cpu')
    photo_paths, photo_features, photo_manifest = photo_sample(split)
    ck = torch.jit.load('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt', map_location='cpu')
    model = build_model(ck.state_dict()).float().cuda().eval().requires_grad_(False); del ck
    assert digest(model) == expected
    reader = Reader(model); geometry = reader.geometry; domains = {}; errors = {}
    print('GEOMETRY', split, json.dumps(geometry), flush=True)
    for domain, paths, reference in [('sketch', cached['paths'], cached['native']),
                                      ('photo', photo_paths, photo_features)]:
        assert len(paths) == 1024
        features = {}; observations = []
        for batch, pixels in enumerate(DataLoader(Images(paths), batch_size=32, num_workers=2, shuffle=False)):
            values, obs, checks = reader(pixels.cuda(), verify=batch == 0)
            prior = reference[32*batch:32*batch+len(pixels)]
            checks['native_cache'] = float((values['native'].cpu()-prior).abs().max())
            assert checks['native_cache'] < 3e-6
            if domain == 'sketch': assert torch.equal(values['native'].cpu(), prior)
            for k, v in values.items(): features.setdefault(k, []).append(v.cpu())
            observations.append(obs.cpu())
            for k, v in checks.items(): errors[domain+'_'+k] = max(errors.get(domain+'_'+k, 0.), v)
            if batch % 8 == 0: print('BATCH', split, domain, batch, round(time.time()-start, 1), flush=True)
        domains[domain] = dict(features={k:torch.cat(v) for k,v in features.items()},
                               observations=torch.cat(observations), paths=paths)
    assert digest(model) == expected
    assert not torch.is_grad_enabled() and all(p.grad is None and not p.requires_grad for p in model.parameters())
    del reader, model
    bank = torch.load(B/'raw-text-bank.pt', weights_only=True, map_location='cuda')
    bridge = NativePosterior(torch.load(B/'constants.pt', weights_only=True, map_location='cuda'), bank['source'], 100.)
    outputs = {name:bridge(v.cuda()) for name,v in domains['sketch']['features'].items()}
    for name, v in domains['sketch']['features'].items():
        errors[name+'_query_singleton'] = float((outputs[name][:1]-bridge(v[:1].cuda())).abs().max())
        errors[name+'_query_order'] = float((outputs[name]-bridge(v.flip(0).cuda()).flip(0)).abs().max())
        assert errors[name+'_query_singleton'] < 2e-6 and errors[name+'_query_order'] < 2e-6
    for domain, result in domains.items():
        text = bank['source' if domain == 'sketch' else 'target'].double()
        result['predictions'] = {name:(normalize(v.cuda().double(), dim=-1)@text.T).topk(8, -1).indices.cpu()
                                 for name,v in result['features'].items()}
    # Label boundary: all embeddings, text-query vectors and predictions are fixed.
    _, g, ql, gl, coverage = load_split(split)
    sample_path = P/'semantic-bottleneck-v1'/(split+'-ap.pt')
    deps = json.loads((Path(__file__).parent/'dependencies.json').read_text())
    assert sha(sample_path) == deps[str(sample_path.relative_to(P))]
    sample = torch.load(sample_path, weights_only=True, map_location='cpu')
    assert sample['paths'] == cached['paths']; ql = ql[sample['indices']]
    roles = torch.load(P/'concept-roles-v1'/(split+'-evidence.pt'), weights_only=True, map_location='cpu')
    assert roles['paths'] == cached['paths']
    assert torch.equal(domains['sketch']['predictions']['native'], roles['ids'])
    words = json.loads((B/'words.json').read_text())
    canon = lambda s: re.sub('[^a-z0-9]', '', s.lower()); lookup = {canon(w):i for i,w in enumerate(words)}
    recognition = {}; observation_summary = {}
    for domain, result in domains.items():
        names = [Path(p).parent.name for p in result['paths']]
        truth = torch.tensor([lookup.get(canon(c), -1) for c in names]); covered = truth >= 0
        if domain == 'sketch': assert torch.equal(truth, roles['truth'])
        result['truth'] = truth
        native_correct = result['predictions']['native'][:, 0] == truth; recognition[domain] = {}
        for name, ids in result['predictions'].items():
            correct = ids[:, 0] == truth
            recognition[domain][name] = dict(covered=int(covered.sum()), top1=mean(correct[covered]),
                top8=mean((ids[covered] == truth[covered, None]).any(-1)),
                corrected=int((correct & ~native_correct & covered).sum()),
                broken=int((~correct & native_correct & covered).sum()))
        obs = result['observations'].double()
        observation_summary[domain] = dict(zip(Reader.axes, obs.mean(0).tolist()))
    metric = per_query_metrics(); rows = []; saved = {}
    for name, query in outputs.items():
        ap, pr, mk, pk = metric(query, g, ql, gl, split)
        saved[name] = dict(ap=ap, precision=pr)
        delta = ap - saved['native']['ap']; rec = recognition['sketch'][name]
        row = dict(condition=name, mAP=float(ap.mean()), precision=float(pr.mean()), map_k=mk, p_k=pk,
                   delta_native=float(delta.mean()), paired_se=float(delta.std()/1024**.5),
                   class_macro_delta=float(torch.stack([delta[ql == c].mean() for c in ql.unique()]).mean()),
                   top1_covered=rec['top1'], corrected=rec['corrected'], broken=rec['broken'])
        rows.append(row); print('RESULT', split, json.dumps(row), flush=True)
    expected_native = {'sketchy_1': .6575173139572144, 'sketchy_2': .6716510653495789, 'tuberlin': .6681676506996155}
    assert abs(rows[0]['mAP'] - expected_native[split]) < 1e-6
    primary = saved['overlap']['ap']; comparisons = {}
    for control in ['native', 'interpolated_tokens', 'overlap_row_only']:
        d = primary - saved[control]['ap']
        comparisons[control] = dict(mean=mean(d), paired_se=float(d.std()/1024**.5),
            better=int((d > 1e-6).sum()), worse=int((d < -1e-6).sum()))
    rec = recognition['sketch']['overlap']
    passed = (comparisons['native']['mean'] > .01 and
              all(comparisons[k]['mean'] > 0 for k in ['interpolated_tokens', 'overlap_row_only']) and
              rec['corrected'] > rec['broken'])
    bins = []
    ratio = domains['sketch']['observations'][:, 0]
    for ix in torch.tensor_split(ratio.argsort(stable=True), 4):
        bins.append(dict(queries=len(ix), null_fraction=mean(ratio[ix]), native_mAP=mean(saved['native']['ap'][ix]),
                         overlap_delta=mean(primary[ix]-saved['native']['ap'][ix]),
                         null_restoration_delta=mean(primary[ix]-saved['overlap_row_only']['ap'][ix])))
    raw_path = O/(split+'-raw.pt')
    torch.save(dict(domains=domains, outputs={k:v.cpu() for k,v in outputs.items()}), raw_path)
    compact = {d:{k:v for k,v in r.items() if k != 'features'} for d,r in domains.items()}
    torch.save(dict(domains=compact, results=saved, indices=sample['indices']), O/(split+'-evidence.pt'))
    report = dict(split=split, queries=1024, gallery=len(g), full_benchmark=False, diagnostic_only=True,
        results=rows, primary_comparisons=comparisons, preregistered_gate_passed=passed,
        recognition=recognition, observations=observation_summary, observation_axes=Reader.axes,
        geometry=geometry, null_energy_quartiles=bins, errors=errors, native_cache_exact=True,
        parameter_sha256=expected, parameters_unchanged=True,
        source_sha256={p.name:sha(p) for p in Path(__file__).parent.iterdir() if p.is_file()},
        input_hashes=dict(sketch_cache=sha(cached_path), sample=sha(sample_path), constants=sha(B/'constants.pt'),
                          text_bank=sha(B/'raw-text-bank.pt'), photo_sample=photo_manifest),
        raw_remote=dict(path=str(raw_path), sha256=sha(raw_path), bytes=raw_path.stat().st_size),
        coverage=coverage, protocol=protocol(), training=False, gradients=False, ensemble=False,
        inference_image_augmentation=False, artificial_row_space_control=True, inductive=True, seconds=time.time()-start)
    (O/(split+'.json')).write_text(json.dumps(report, indent=2)); print('COMPLETE', split, flush=True)


if __name__ == '__main__': main(sys.argv[1])
