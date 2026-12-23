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
        if layer in (1,5,11):
            estimate=target.clone()
            for step in range(200):
                estimate=target-block.mlp(block.ln_2(estimate))
            residual=(estimate+block.mlp(block.ln_2(estimate))-target).norm(dim=1)/target.norm(dim=1)
            separation=(estimate-truth).norm(dim=1)/truth.norm(dim=1)
            selected=((residual<1e-5)&(separation>.1)).nonzero().flatten()[:64]
            import copy
            mlp=copy.deepcopy(block.mlp).double();norm=copy.deepcopy(block.ln_2).double()
            def residual64(z):
                normalized=torch.nn.functional.layer_norm(z,(512,),norm.weight,norm.bias,norm.eps)
                return mlp(normalized)
            if len(selected):
                real=truth[selected].double(); goal=real+residual64(real)
                alternative=estimate[selected].double()
                for _ in range(100):alternative=goal-residual64(alternative)
                error=(alternative+residual64(alternative)-goal).norm(dim=1)/goal.norm(dim=1)
                distance=(alternative-real).norm(dim=1)/real.norm(dim=1)
                verified=(error<1e-9)&(distance>.1)
                arrays[f'layer{layer}']=torch.cat((real,alternative),1).cpu().numpy()
                arrays[f'indices{layer}']=selected.cpu().numpy()
                rows.append(dict(layer=layer,selected=len(selected),verified_distinct=int(verified.sum()),max_relative_residual=float(error.max()),min_relative_separation=float(distance.min()),median_relative_separation=float(distance.median())))
            else:rows.append(dict(layer=layer,selected=0,verified_distinct=0))
            print(rows[-1],flush=True)
        x = x + block.mlp(block.ln_2(x))

    np.savez_compressed(OUT/f'roots-{role}-rows.npz',**arrays)
    (OUT/f'roots-{role}.json').write_text(json.dumps(dict(role=role,words=len(words),seed=42,
        dtype='FP32 states, true FP64 residual validation',diagnostic_only=True,parameter_updates=0,
        seconds=time.monotonic()-started,rows=rows),indent=2))

if __name__ == '__main__':
    main(sys.argv[1])
