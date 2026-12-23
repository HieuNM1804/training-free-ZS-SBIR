"""Test forward-only inversion on states from the frozen CLIP text encoder."""
import json
import sys
import time
from pathlib import Path
import numpy as np
import torch

BASE = Path('/kaggle/working/clip-rank')
OUT = BASE / 'text-residual-inverse-audit'
sys.path.insert(0, str(BASE / 'residual-evidence-audit'))
from native_clip import build_model


@torch.inference_mode()
def main(role):
    torch.set_num_threads(1)
    torch.manual_seed(42)
    checkpoint = '/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt'
    original = torch.jit.load(checkpoint, map_location='cpu')
    model = build_model(original.state_dict()).float().cuda().eval()
    model.requires_grad_(False)
    del original
    scope = {}
    exec((BASE / 'export.py').read_text().split('\npt = ')[0], scope)
    words = json.loads((BASE / 'words.json').read_text())
    template = 'a drawing of a {}.' if role == 'drawing' else 'a photo of the {}.'
    encoded = scope['tokenizer']([template.format(w) for w in words])['input_ids']
    ids = torch.zeros(len(words), 77, device='cuda', dtype=torch.long)
    for i, row in enumerate(encoded):
        ids[i, :len(row)] = torch.tensor(row, device='cuda')
    x = (model.token_embedding(ids) + model.positional_embedding).permute(1, 0, 2)
    end = ids.argmax(-1)
    batch = torch.arange(len(ids), device='cuda')
    rows, arrays = [], {}
    started = time.monotonic()
    for layer, block in enumerate(model.transformer.resblocks):
        x = x + block.attention(block.ln_1(x))
        truth = x[end, batch].clone()
        target = truth + block.mlp(block.ln_2(truth))
        for damping in (1., .25, .0625):
            estimate = target.clone()
            for step in range(1, 201):
                proposal = target - block.mlp(block.ln_2(estimate))
                estimate = estimate + damping * (proposal - estimate)
                if step in (10, 50, 200):
                    reconstructed = estimate + block.mlp(block.ln_2(estimate))
                    residual = (reconstructed-target).norm(dim=1)/target.norm(dim=1)
                    recovery = (estimate-truth).norm(dim=1)/truth.norm(dim=1)
                    assert torch.isfinite(residual).all() and torch.isfinite(recovery).all()
                    key = f'layer{layer}_d{damping}_step{step}'
                    arrays[key] = torch.stack((residual,recovery),1).cpu().numpy()
                    rows.append(dict(layer=layer,damping=damping,steps=step,
                        residual_quantiles=torch.quantile(residual,torch.tensor([.5,.95,1.],device='cuda')).tolist(),
                        recovery_quantiles=torch.quantile(recovery,torch.tensor([.5,.95,1.],device='cuda')).tolist(),
                        recovered_fraction=float((recovery<.001).float().mean())))
        x = x + block.mlp(block.ln_2(x))
        print(layer, rows[-3:], flush=True)
    np.savez_compressed(OUT/f'{role}-rows.npz',**arrays)
    (OUT/f'{role}.json').write_text(json.dumps(dict(role=role,words=len(words),seed=42,
        dtype='float32',diagnostic_only=True,parameter_updates=0,
        seconds=time.monotonic()-started,rows=rows),indent=2))

if __name__ == '__main__':
    main(sys.argv[1])
