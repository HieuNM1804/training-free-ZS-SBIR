"""Factorial activation patching at the original final-block input."""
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
O = P / 'layout-mediation-v1'
sys.path.insert(0, str(B))
os.environ['SBIR_DATA_ROOT'] = str(P)
from native_clip import build_model
from image_data import Images
from reader import LayoutEvidence


def digest(model):
    h = hashlib.sha256()
    for p in model.parameters():
        h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def mean(x):
    return float(x.double().mean()) if x.numel() else None


@torch.inference_mode()
def main(split):
    start = time.time()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    sample = torch.load(P / 'semantic-bottleneck-v1' / (split + '-ap.pt'), weights_only=True)
    paths, ix = sample['paths'], sample['indices']
    bank = torch.load(B / 'raw-text-bank.pt', map_location='cuda', weights_only=True)
    text = normalize(bank['source'].double(), dim=-1)
    ck = torch.jit.load('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt', map_location='cpu')
    model = build_model(ck.state_dict()).float().cuda().eval().requires_grad_(False)
    del ck
    expected = json.loads((B / 'config.json').read_text())['clip_parameter_sha256']
    assert digest(model) == expected
    reader = LayoutEvidence(model)
    features = {'native': []}
    for direction in ('permuted', 'inverse'):
        for name in ('both_changed', 'cls_changed', 'patches_changed'):
            features[direction + '_' + name] = []
    errors = dict(native_replay=0., changed_replay=0.)
    def finish(cls, patches):
        v = model.visual
        incoming = torch.cat((cls[:, None], patches), 1).permute(1, 0, 2)
        y = v.transformer.resblocks[-1](incoming).permute(1, 0, 2)
        return normalize(v.ln_post(y[:, 0]) @ v.proj, dim=-1)
    for batch, pixels in enumerate(DataLoader(Images(paths), batch_size=32, num_workers=2, shuffle=False)):
        tokens = reader.tokens(pixels.cuda())
        native, trace = reader.read(tokens, reader.positions['native'])
        n = trace[-2]
        errors['native_replay'] = max(errors['native_replay'], float((finish(n[:, 0], n[:, 1:]) - native).abs().max()))
        features['native'].append(native.cpu())
        for direction in ('permuted', 'inverse'):
            changed, trace = reader.read(tokens, reader.positions[direction])
            c = trace[-2]
            errors['changed_replay'] = max(errors['changed_replay'], float((finish(c[:, 0], c[:, 1:]) - changed).abs().max()))
            features[direction + '_both_changed'].append(changed.cpu())
            features[direction + '_cls_changed'].append(finish(c[:, 0], n[:, 1:]).cpu())
            features[direction + '_patches_changed'].append(finish(n[:, 0], c[:, 1:]).cpu())
        if batch % 8 == 0:
            print('BATCH', split, batch, time.time() - start, errors, flush=True)
    assert max(errors.values()) < 2e-6, errors
    assert digest(model) == expected and all(p.grad is None and not p.requires_grad for p in model.parameters())
    features = {k: torch.cat(v) for k, v in features.items()}
    scores = {k: (normalize(v.cuda().double(), dim=-1) @ text.T).cpu() for k, v in features.items()}
    # All activation interventions and scores are fixed before labels.
    roles = torch.load(P / 'concept-roles-v1' / (split + '-evidence.pt'), weights_only=True)
    assert paths == roles['paths'] and torch.equal(ix, roles['indices'])
    truth, ids = roles['truth'], roles['ids']
    covered = truth >= 0
    recognition = {}
    for name, value in scores.items():
        top = value.topk(8, -1).indices
        recognition[name] = dict(top1_covered=mean(top[covered, 0] == truth[covered]),
            top8_covered=mean((top[covered] == truth[covered, None]).any(-1)),
            native_feature_cosine=mean((features[name] * features['native']).sum(-1)),
            groups={k: dict(count=int(m.sum()), exact_top1=mean(top[m, 0] == truth[m]))
                for k, m in sample['groups'].items() if k != 'uncovered'})
    effects, summaries = {}, {}
    for direction in ('permuted', 'inverse'):
        nn = scores['native']
        pp = scores[direction + '_both_changed']
        pn = scores[direction + '_cls_changed']
        np = scores[direction + '_patches_changed']
        cls = ((nn - pn) + (np - pp)) / 2
        patch = ((nn - np) + (pn - pp)) / 2
        total = nn - pp
        errors[direction + '_shapley_reconstruction'] = float((cls + patch - total).abs().max())
        assert errors[direction + '_shapley_reconstruction'] < 1e-12
        effect = dict(cls=cls.gather(1, ids), patches=patch.gather(1, ids), total=total.gather(1, ids),
                      interaction=(nn - pn - np + pp).gather(1, ids))
        effects[direction] = effect
        summaries[direction] = {k: dict(mean=mean(v), mean_absolute=mean(v.abs()),
            group_mean={g: mean(v[m]) for g, m in sample['groups'].items()}) for k, v in effect.items()}
    torch.save(dict(paths=paths, indices=ix, ids=ids, truth=truth, features=features, effects=effects), O / (split + '-evidence.pt'))
    report = dict(split=split, sampled_queries=len(paths), diagnostic_only=True, full_benchmark=False,
        recognition=recognition, mediation=summaries, controls=errors, parameter_sha256=expected,
        signals_fixed_before_labels=True, training=False, gradients=False, ensemble=False,
        augmentation_averaging=False, inference_rule_fitted=False, seconds=time.time() - start,
        interpretation_limit='Final-block activation patching under layout corruption; not an inference rule or a universal statement about semantic information.')
    (O / (split + '.json')).write_text(json.dumps(report, indent=2))
    print('COMPLETE', split, json.dumps(report), flush=True)


if __name__ == '__main__':
    main(sys.argv[1])
