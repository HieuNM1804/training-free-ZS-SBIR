"""Describe heterogeneous reset effects; never construct or fit a selector."""
from pathlib import Path
import json
import torch
from torch.nn.functional import normalize
P = Path('/kaggle/working/clip-rank')
B = P / 'baseline-k8-sum-branch/package'
O = P / 'content-free-readout-v1'


def corr(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    a, b = a - a.mean(), b - b.mean()
    den = a.norm() * b.norm()
    return float((a * b).sum() / den) if den > 0 else None


@torch.inference_mode()
def main():
    assert P.is_dir()
    torch.set_num_threads(2)
    source = normalize(torch.load(B / 'raw-text-bank.pt', weights_only=True)['source'].double(), dim=-1)
    for split in ('sketchy_1', 'sketchy_2', 'tuberlin'):
        x = torch.load(O / (split + '-evidence.pt'), weights_only=True)
        observable = {}
        for name in ('native', 'blank_cls', 'blank_query_only'):
            scores = normalize(x['features'][name].double(), dim=-1) @ source.T
            top = scores.topk(8, -1).values
            p = (100 * top).softmax(-1)
            observable[name + '_entropy'] = -(p * p.clamp_min(1e-30).log()).sum(-1)
            observable[name + '_confidence'] = p[:, 0]
            observable[name + '_margin'] = top[:, 0] - top[:, 1]
        observable['reset_entropy_change'] = observable['blank_cls_entropy'] - observable['native_entropy']
        observable['reset_confidence_change'] = observable['blank_cls_confidence'] - observable['native_confidence']
        # Fixed observables above; labeled retrieval outcomes below.
        ap = x['results']['native']['ap']
        reset = x['results']['blank_cls']['ap']
        route = x['results']['blank_query_only']['ap']
        delta = reset - ap
        report = dict(split=split, diagnostic_only=True, selector_fitted=False, retrieval_rule=False,
            native_mAP=float(ap.mean()),
            label_oracle_native_or_reset=float(torch.maximum(ap, reset).mean()),
            label_oracle_among_three=float(torch.stack((ap, reset, route)).max(0).values.mean()),
            reset_improves_fraction=float((delta > 1e-5).float().mean()),
            reset_harms_fraction=float((delta < -1e-5).float().mean()),
            reset_gain_correlations={k: corr(v, delta) for k, v in observable.items()},
            caveat='Oracle uses per-query AP labels, is not an inference method, and bounds only choosing these complete outputs. Confidence correlations are descriptive; no fitted threshold or selector follows.')
        (O / (split + '-diagnosis.json')).write_text(json.dumps(report, indent=2))
        print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
