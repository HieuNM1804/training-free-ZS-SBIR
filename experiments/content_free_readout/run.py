"""Evaluate a frozen reference-state readout and its routing control."""
from pathlib import Path
import hashlib
import json
import os
import sys
import time
import torch
from torch.nn.functional import normalize
from torch.utils.data import DataLoader
P = Path('/kaggle/working/clip-rank')
B = P / 'baseline-k8-sum-branch/package'
O = P / 'content-free-readout-v1'
sys.path.insert(0, str(B))
os.environ['SBIR_DATA_ROOT'] = str(P)
from native_clip import build_model
from image_data import Images
from original_data import load_split
from predict import load_model
from ablation_protocol import protocol
from diagnostics import per_query_metrics
from vector_query import vector_query
from readout import ContentFreeReadout


def digest(model):
    h = hashlib.sha256()
    for p in model.parameters():
        h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()


@torch.inference_mode()
def main(split):
    start = time.time()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    q, g, ql, gl, coverage = load_split(split)
    sample = torch.load(P / 'semantic-bottleneck-v1' / (split + '-ap.pt'), weights_only=True)
    ix, paths, groups = sample['indices'], sample['paths'], sample['groups']
    q, ql = q[ix], ql[ix]
    reference = torch.load(P / 'layer-evidence-v1' / (split + '-sketch.pt'), weights_only=True)
    assert paths == reference['paths']
    ck = torch.jit.load('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt', map_location='cpu')
    model = build_model(ck.state_dict()).float().cuda().eval().requires_grad_(False)
    del ck
    expected = json.loads((B / 'config.json').read_text())['clip_parameter_sha256']
    assert digest(model) == expected
    reader = ContentFreeReadout(model)
    features = {name: [] for name in reader.names}
    stats, errors = {}, {}
    for batch, pixels in enumerate(DataLoader(Images(paths), batch_size=32, num_workers=2, shuffle=False)):
        values, checks, state = reader(pixels.cuda())
        for name, value in values.items():
            features[name].append(value)
        for key, value in checks.items():
            errors[key] = max(errors.get(key, 0.), value)
        for key, value in state.items():
            stats.setdefault(key, []).append(value.cpu())
        if batch % 8 == 0:
            print('BATCH', split, batch, time.time() - start, errors, flush=True)
    reader.close()
    features = {name: torch.cat(value) for name, value in features.items()}
    assert torch.equal(features['native'].cpu(), reference['native'])
    assert digest(model) == expected and all(p.grad is None and not p.requires_grad for p in model.parameters())
    scale = float(model.logit_scale.exp())
    del model
    raw = torch.load(B / 'raw-text-bank.pt', weights_only=True, map_location='cuda')
    text = normalize(raw['source'].double(), dim=-1)
    base = load_model('cuda')
    outputs, ids_by = {}, {}
    for name, feature in features.items():
        # Use the original cached query for the reference and every transport term.
        source = q if name == 'native' else feature
        logits = scale * (normalize(source.double(), dim=-1) @ text.T)
        values, ids = logits.topk(8, -1)
        p = torch.zeros_like(logits).scatter_(1, ids, values.softmax(-1))
        outputs[name] = vector_query(base, q, p)
        ids_by[name] = ids.cpu()
    # All method outputs are fixed before label-dependent diagnostics.
    roles = torch.load(P / 'concept-roles-v1' / (split + '-evidence.pt'), weights_only=True)
    assert paths == roles['paths'] and torch.equal(ix, roles['indices'])
    truth, covered = roles['truth'], roles['truth'] >= 0
    metric = per_query_metrics()
    results, saved = [], {}
    for name, output in outputs.items():
        ap, precision, mk, pk = metric(output, g, ql, gl, split)
        saved[name] = dict(ap=ap, precision=precision)
        delta = ap - saved['native']['ap']
        ids = ids_by[name]
        row = dict(condition=name, mAP=float(ap.mean()), precision=float(precision.mean()), map_k=mk, p_k=pk,
            delta_native=float(delta.mean()), paired_query_se=float(delta.std() / len(delta)**.5),
            top1_covered=float((ids[covered, 0] == truth[covered]).float().mean()),
            top8_covered=float((ids[covered] == truth[covered, None]).any(-1).float().mean()),
            groups={k: dict(count=int(m.sum()), mAP=float(ap[m].mean()), delta=float(delta[m].mean()))
                for k, m in groups.items()})
        results.append(row)
        print('RESULT', split, json.dumps(row), flush=True)
    torch.save(dict(paths=paths, indices=ix, ids=ids_by, results=saved,
                    features={k: v.cpu() for k, v in features.items()},
                    stats={k: torch.cat(v) for k, v in stats.items()}), O / (split + '-evidence.pt'))
    report = dict(split=split, sampled_queries=len(q), gallery=len(g), diagnostic_only=True, full_benchmark=False,
        results=results, controls=errors, parameter_sha256=expected, coverage=coverage, protocol=protocol(),
        training=False, gradients=False, augmentation=False, ensemble=False, labels_input_to_method=False,
        gallery_population_statistics=False, parameters_selected_on_unseen=False, seconds=time.time() - start,
        stats={k: float(torch.cat(v).mean()) for k, v in stats.items()})
    (O / (split + '.json')).write_text(json.dumps(report, indent=2))
    print('COMPLETE', split, flush=True)


if __name__ == '__main__':
    main(sys.argv[1])
