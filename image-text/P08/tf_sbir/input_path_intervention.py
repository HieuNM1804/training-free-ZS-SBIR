"""First-block direct paths. The original pixels, residual stream and global normalization stay fixed."""

import torch
from torch.nn import functional as F

from tf_sbir.patch_input_domain import trace


def split(t, heads):
    return t.reshape(*t.shape[:2], heads, -1).transpose(1, 2)


@torch.inference_mode()
def updates(v, pixels):
    stats, sense, error, saved = trace(v, pixels)
    assert error.max() < 2e-4
    cls, x, logits, components, values, actual = saved
    dc, detail, _, _ = values
    block = v.transformer.resblocks[0]
    z = torch.cat((cls, x), dim=1)
    norm = block.ln_1(z)
    attn = block.attn
    wq, wk, wv = attn.in_proj_weight.chunk(3)
    bq, bk, bv = attn.in_proj_bias.chunk(3)
    h = attn.num_heads
    query = split(F.linear(norm, wq, bq), h)
    keys = split(F.linear(norm, wk), h)
    weights = (query@keys.transpose(2, 3) / query.shape[-1]**.5).softmax(3)
    project = lambda field: F.linear(field.transpose(1, 2).flatten(2), attn.out_proj.weight)
    main = z+project(weights@actual)+attn.out_proj.bias
    original = z + block.attention(norm.transpose(0, 1)).transpose(0, 1)
    replay = (main-original).abs().max()
    assert replay < 1e-4
    patches = weights[:, :, :, 1:]
    total = project(patches @ dc)
    fixed = project(patches.sum(3, keepdim=True) * dc.mean(2, keepdim=True))
    selection = total-fixed
    detail_direct = project(patches @ detail)
    length = total.norm(dim=2, keepdim=True)
    # Scrambling preserves each update norm while destroying the coordinate assignment.
    null = total.roll(137, 2)
    matched_detail = F.normalize(detail_direct, dim=2)*length
    cls_path = torch.zeros_like(total)
    cls_path[:, 0] = total[:, 0]
    shift = components[:, :, :, 0]
    # The last counterfactual changes only the first CLS query's key logits.
    k = logits.clone()
    k[:, :, 1:] -= shift
    difference = (logits.softmax(2) - k.softmax(2)).unsqueeze(2) @ actual
    key_path = torch.zeros_like(total)
    key_path[:, :1] = project(difference)
    outputs = {"original": original, "all": original-total, "cls": original-cls_path,
               "patch": original-(total-cls_path), "common": original-fixed, "select": original-selection,
               "null": original-null, "detail": original-matched_detail, "keys": original-key_path}
    return outputs, torch.stack([replay, (outputs["cls"]+outputs["patch"]-outputs["all"]-original).abs().max(),
                      (total.norm(dim=2)-null.norm(dim=2)).abs().max(),
                      (length[:, :, 0]-matched_detail.norm(dim=2)).abs().max(),
                      (outputs["common"]+outputs["select"]-outputs["all"]-original).abs().max()])


def finish(reader, h):
    v = reader.visual
    x = h.transpose(0, 1)
    first = reader.blocks[0]
    x = x + first.mlp(first.ln_2(x))
    for block in reader.blocks[1:]:
        x = block(x)
    return F.normalize(v.ln_post(x[0]) @ v.proj)
