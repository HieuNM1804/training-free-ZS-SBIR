"""Measure label-free necessity before loading concept utility outcomes."""
from pathlib import Path
import hashlib, json, os, sys, time
import torch
from torch.nn.functional import normalize
from torch.utils.data import DataLoader
P = Path('/kaggle/working/clip-rank')
B = P / 'baseline-k8-sum-branch/package'
O = P / 'patch-necessity-v1'
sys.path.insert(0, str(B))
os.environ['SBIR_DATA_ROOT'] = str(P)
from native_clip import build_model
from image_data import Images
from original_data import load_split
from ablation_protocol import protocol
from reader import PatchNecessity


def digest(model):
    h = hashlib.sha256()
    for p in model.parameters(): h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def corr(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    a, b = a - a.mean(), b - b.mean()
    den = a.norm() * b.norm()
    return float((a * b).sum() / den) if den > 0 else None


def auc(score, target):
    # Rank AUC with exact average ranks for tied values.
    score, target = score.double().flatten(), target.bool().flatten()
    npos, nneg = int(target.sum()), int((~target).sum())
    if npos == 0 or nneg == 0: return None
    order = score.argsort(); values = score[order]
    _, counts = torch.unique_consecutive(values, return_counts=True)
    ends = counts.cumsum(0).double()
    ranks = torch.repeat_interleave(ends - (counts.double() - 1) / 2, counts)
    return float((ranks[target[order]].sum() - npos * (npos + 1) / 2) / (npos * nneg))


@torch.inference_mode()
def main(split):
    start = time.time(); torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    q, g, ql, gl, coverage = load_split(split)
    sample = torch.load(P / 'semantic-bottleneck-v1' / (split + '-ap.pt'), weights_only=True)
    paths, ix = sample['paths'], sample['indices']; q = q[ix]
    del g, ql, gl
    raw = torch.load(B / 'raw-text-bank.pt', weights_only=True, map_location='cuda')
    source = normalize(raw['source'].double(), dim=-1)
    cosine, ids = (normalize(q.double(), dim=-1) @ source.T).topk(8, -1)
    weights = (100 * cosine).softmax(-1)
    ck = torch.jit.load('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt', map_location='cpu')
    model = build_model(ck.state_dict()).float().cuda().eval().requires_grad_(False); del ck
    expected = json.loads((B / 'config.json').read_text())['clip_parameter_sha256']
    assert digest(model) == expected
    reference = torch.load(P / 'layer-evidence-v1' / (split + '-sketch.pt'), weights_only=True)
    assert paths == reference['paths']
    reader = PatchNecessity(model)
    native_rows, delta_rows, ink_rows, attention_rows = [], [], [], []
    errors = dict(replay_error=0., attention_error=0., zero_error=0.)
    for batch, pixels in enumerate(DataLoader(Images(paths), batch_size=32, num_workers=2, shuffle=False)):
        result = reader(pixels.cuda()); sl = slice(32 * batch, 32 * batch + len(pixels))
        selected = source[ids[sl]]
        effect = torch.einsum('bnd,bkd->bnk', result['native'][:, None].double() - result['removed'].double(), selected)
        native_rows.append(result['native'].cpu()); delta_rows.append(effect.cpu())
        ink_rows.append(result['occupied'].cpu()); attention_rows.append(result['patch_attention'].cpu())
        for key in errors: errors[key] = max(errors[key], result[key])
        if batch % 8 == 0: print('BATCH', split, batch, time.time() - start, errors, flush=True)
    reader.close()
    assert torch.equal(torch.cat(native_rows), reference['native'])
    assert digest(model) == expected and all(p.grad is None and not p.requires_grad for p in model.parameters())
    assert not torch.is_grad_enabled()
    effect, ink = torch.cat(delta_rows), torch.cat(ink_rows)
    ink_effect = effect * ink[:, :, None]
    positive = ink_effect.clamp_min(0)
    absolute = ink_effect.abs()
    pos_mass = positive.sum(1)
    distribution = positive / pos_mass[:, None].clamp_min(1e-30)
    support = (-(distribution * distribution.clamp_min(1e-30).log()).sum(1)).exp()
    support[pos_mass == 0] = 0
    signals = dict(native_cosine=cosine.cpu(), posterior=weights.cpu(),
                   ink_signed=ink_effect.sum(1), ink_positive=pos_mass,
                   ink_absolute_fraction=absolute.sum(1) / effect.abs().sum(1).clamp_min(1e-30),
                   ink_positive_fraction=pos_mass / absolute.sum(1).clamp_min(1e-30),
                   effective_positive_ink_support=support)
    assert all(torch.isfinite(v).all() for v in signals.values())
    # All observable signals are now fixed. Only here load label-dependent outcomes.
    roles = torch.load(P / 'concept-roles-v1' / (split + '-evidence.pt'), weights_only=True)
    assert paths == roles['paths'] and torch.equal(ix, roles['indices'])
    assert torch.equal(ids.cpu(), roles['ids'])
    assert float((weights.cpu() - roles['weights']).abs().max()) < 1e-12
    impact = roles['impact']; truth = roles['truth']; ids = ids.cpu()
    match = ids == truth[:, None]; present = match.any(-1)
    non_tie = impact.abs() > 1e-5
    rows = {}
    for name, value in signals.items():
        rows[name] = dict(utility_pearson=corr(value, impact),
            utility_within_query_pearson=corr(value - value.mean(-1, keepdim=True), impact - impact.mean(-1, keepdim=True)),
            utility_within_rank_pearson=[corr(value[:, j], impact[:, j]) for j in range(8)],
            utility_positive_auc=auc(value[non_tie], impact[non_tie] > 0),
            exact_name_argmax_within_top8=float(match[present].gather(1, value[present].argmax(-1)[:, None]).float().mean()),
            exact_name_argmax_when_rank2_8=float(match[present & ~match[:, 0]].gather(1, value[present & ~match[:, 0]].argmax(-1)[:, None]).float().mean()),
            mean_by_group={k:float(value[m].mean()) for k,m in sample['groups'].items()})
    payload = dict(paths=paths, indices=ix, ids=ids, effect=effect, occupied=ink,
                   patch_attention=torch.cat(attention_rows), signals=signals, impact=impact, truth=truth)
    torch.save(payload, O / (split + '-evidence.pt'))
    report = dict(split=split, sampled_queries=len(q), full_benchmark=False, diagnostic_only=True,
                  associations=rows, controls=errors, parameter_sha256=expected, coverage=coverage, protocol=protocol(),
                  signals_fixed_before_labels=True, training=False, gradients=False, augmentation=False, ensemble=False,
                  inference_rule_fitted=False, seconds=time.time()-start,
                  interpretation_limit='Late patch positions contain contextual information; necessity is not semantic presence or a deployable scoring rule.')
    (O / (split + '.json')).write_text(json.dumps(report, indent=2))
    print('COMPLETE', split, json.dumps(report), flush=True)


if __name__ == '__main__': main(sys.argv[1])
