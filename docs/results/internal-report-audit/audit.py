"""Measure semantic information in the existing heads of frozen CLIP."""
import json
import sys
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F

BASE = Path('/kaggle/working/clip-rank')
OUT = BASE / 'internal-report-audit'
sys.path.insert(0, str(BASE / 'residual-evidence-audit'))
sys.path.insert(0, str(BASE / 'state-interchange'))
from native_clip import build_model
from pilot import load
from study import CK


def decompose(visual, tokens):
    block = visual.transformer.resblocks[-1]
    b, n, width = tokens.shape
    heads = block.attn.num_heads
    depth = width // heads
    normalized = block.ln_1(tokens)
    q, k, v = F.linear(normalized, block.attn.in_proj_weight, block.attn.in_proj_bias).chunk(3, -1)
    q = q[:, :1].reshape(b, 1, heads, depth).transpose(1, 2)
    k = k.reshape(b, n, heads, depth).transpose(1, 2)
    v = v.reshape(b, n, heads, depth).transpose(1, 2)
    attention = ((q @ k.transpose(-1, -2)) / depth**.5).softmax(-1)
    values = (attention @ v).squeeze(2)
    outputs = block.attn.out_proj.weight.reshape(width, heads, depth)
    contribution = torch.einsum('bhd,ohd->bho', values, outputs)
    summed = contribution.sum(1) + block.attn.out_proj.bias
    normal = normalized.transpose(0, 1)
    reference = block.attn(normal[:1], normal, normal, need_weights=False)[0][0]
    error = float((summed.float() - reference.float()).abs().max())
    center = contribution.float() - contribution.float().mean(-1, keepdim=True)
    direct = (center * visual.ln_post.weight.float()) @ visual.proj.float()
    head_features = F.normalize(direct, dim=-1)
    residual = tokens[:, 0] + reference
    final = residual + block.mlp(block.ln_2(residual))
    native = F.normalize((visual.ln_post(final) @ visual.proj).float(), dim=-1)
    return head_features, native, error


@torch.inference_mode()
def main(split):
    torch.set_num_threads(1)
    torch.manual_seed(42)
    classes = json.loads((BASE / 'classes.json').read_text())[split]
    original = torch.jit.load(CK, map_location='cpu')
    model = build_model(original.state_dict()).cuda().eval()
    model.requires_grad_(False)
    del original
    scope = {}
    exec((BASE / 'export.py').read_text().split('\npt = ')[0], scope)
    records = []
    for role, template in [('sketch', 'a drawing of a {}.'), ('photo', 'a photo of the {}.')]:
        encoded = scope['tokenizer']([template.format(c) for c in classes])['input_ids']
        ids = torch.zeros(len(encoded), 77, dtype=torch.long, device='cuda')
        for i, row in enumerate(encoded):
            ids[i, :len(row)] = torch.tensor(row, device='cuda')
        text = F.normalize(model.encode_text(ids).float(), dim=1)
        tokens, labels = load(role, classes)
        predicted, baseline, errors = [], [], []
        for first in range(0, len(tokens), 128):
            h, native, error = decompose(model.visual, tokens[first:first+128].cuda())
            predicted.append((h @ text.T).argmax(-1).cpu())
            baseline.append((native @ text.T).argmax(-1).cpu())
            errors.append(error)
        predictions = torch.cat(predicted)
        baseline = torch.cat(baseline)
        target = labels.cpu()
        right = predictions.eq(target[:, None])
        generator = torch.Generator().manual_seed(42)
        shuffled = torch.stack([predictions[torch.randperm(len(target), generator=generator), h]
                                for h in range(predictions.shape[1])], 1)
        native_wrong = baseline.ne(target)
        records.append(dict(role=role, count=len(target),
                            head_accuracy_percent=(right.float().mean(0)*100).tolist(),
                            native_accuracy_percent=float((~native_wrong).float().mean()*100),
                            any_head_correct_percent=float(right.any(1).float().mean()*100),
                            shuffled_any_head_correct_percent=float(shuffled.eq(target[:,None]).any(1).float().mean()*100),
                            missed_by_native_recovered_percent=float(right.any(1)[native_wrong].float().mean()*100),
                            maximum_attention_reconstruction_error=max(errors)))
        np.savez_compressed(OUT/f'{split}-{role}.npz', predictions=predictions.numpy(),
                            baseline=baseline.numpy(), labels=target.numpy())
        print(json.dumps(records[-1]), flush=True)
    (OUT/f'{split}.json').write_text(json.dumps(dict(split=split, diagnostic_only=True, rows=records), indent=2))

if __name__ == '__main__':
    main(sys.argv[1])
