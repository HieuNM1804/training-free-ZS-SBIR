"""Evaluate published projection controls with frozen CLIP on both complete Sketchy splits."""
import json
import sys
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F

P = Path('/kaggle/working/clip-rank')
OUT = P / 'projector-controls'
sys.path.insert(0, str(P))
sys.path.insert(0, str(P / 'residual-evidence-audit'))
from kd_eval import _retrieval_metrics
from study import read, CK


def evaluate(q, g, qlabels, glabels, split):
    cutoff = 200 if split == 'sketchy_2' else len(g)
    level = torch.linspace(.75, -.75, cutoff)
    rank_features = torch.stack((level, (1 - level.square()).sqrt()), 1)
    unit = torch.tensor([[1., 0.]])
    result = []
    for start in range(0, len(q), 128):
        orders = (q[start:start+128] @ g.T).topk(cutoff, dim=1).indices.cpu()
        for order, label in zip(orders, qlabels[start:start+128].cpu(), strict=True):
            ap, precision, _, _ = _retrieval_metrics(unit, rank_features, label[None], glabels.cpu()[order], split)
            result.append(torch.stack((ap, precision)))
    return torch.stack(result).numpy()


@torch.inference_mode()
def main(split):
    torch.set_num_threads(1)
    torch.manual_seed(42)
    cats = json.loads((P / 'classes.json').read_text())[split]
    model = torch.jit.load(CK, map_location='cuda').eval()
    sd = model.state_dict()
    qh, original_q, qlabels = read('sketch', cats)
    gh, original_g, glabels = read('photo', cats)
    expected = {'sketchy_1': (14179, 17100), 'sketchy_2': (12694, 12552)}
    assert (len(qh), len(gh)) == expected[split]
    def before_projection(h):
        return F.layer_norm(h[:, -1].cuda().float(), (768,), sd['visual.ln_post.weight'].float(), sd['visual.ln_post.bias'].float())
    q = before_projection(qh)
    g = before_projection(gh)
    del qh, gh
    wi = sd['visual.proj'].float()
    wt = sd['text_projection'].float()
    u, singular, _ = torch.linalg.svd(wi.double() @ wt.double().T, full_matrices=False)
    u = u.float()
    draw, photo = [torch.load(P / f'{name}.pt', weights_only=True).cuda() for name in ('drawing', 'photo')]
    _, _, v = torch.linalg.svd(photo.double() - photo.double().mean(0), full_matrices=False)
    public_basis = v[:256].T.float()
    results = {}
    def record(name, query, gallery):
        values = evaluate(query, gallery, qlabels, glabels, split)
        assert values.shape == (len(q), 2) and np.isfinite(values).all()
        results[name] = values
        print(name, values.mean(0, dtype=np.float64).tolist(), flush=True)

    record('visual_original', original_q, original_g)
    record('visual_native_projection', F.normalize(q @ wi, dim=1), F.normalize(g @ wi, dim=1))
    for name, top, bottom in [('isoclip_full', 0, 0), ('isoclip_middle50', 50, 50), ('isoclip_middle100', 100, 100)]:
        basis = u[:, top:512-bottom]
        projector = basis @ (basis.T @ wi)
        record(name, F.normalize(q @ projector, dim=1), F.normalize(g @ projector, dim=1))
    record('public_noun_pca256', F.normalize(original_q @ public_basis, dim=1), F.normalize(original_g @ public_basis, dim=1))
    np.savez_compressed(OUT / f'rows-{split}.npz', **results)
    report = dict(split=split, queries=len(q), gallery=len(g), seed=42,
                  scores_percent={k: (v.mean(0, dtype=np.float64)*100).tolist() for k,v in results.items()},
                  singular_values=singular.cpu().tolist(),
                  source_equation='IsoCLIP Eq. 10, image projector in OpenAI row-vector convention',
                  pca_vocab='601 approved Open Images nouns, photo template',
                  inference='single image, frozen CLIP, diagnostic controls')
    (OUT / f'{split}.json').write_text(json.dumps(report, indent=2))

if __name__ == '__main__':
    main(sys.argv[1])
