"""Frozen ViT-B/32 embeddings for sketch-to-photo retrieval by cosine similarity."""

import hashlib

import torch
from torch import nn
from torch.nn import functional as F

from .cls_patch_selectivity import reject_reference


class PatchDelivery(nn.Module):
    """Read 512-D unit vectors from RGB tensors preprocessed as in tf_sbir.data."""

    def __init__(self, checkpoint):
        super().__init__()
        with open(checkpoint, "rb") as handle:
            sha = hashlib.file_digest(handle, "sha256").hexdigest()
        if sha != "40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af":
            raise ValueError("Expected the original OpenAI ViT-B/32 checkpoint.")
        self.visual = torch.jit.load(str(checkpoint), map_location="cpu").visual.eval().cuda()
        for parameter in self.visual.parameters():
            parameter.requires_grad_(False)
        self.blocks = list(self.visual.transformer.resblocks.children())
        self.eval()

    @torch.inference_mode()
    def encode_with_baseline(self, pixels):
        v = self.visual
        patches = v.conv1(pixels.to(v.conv1.weight)).flatten(2).transpose(1, 2)
        cls = v.class_embedding.to(patches.dtype).expand(len(patches), 1, -1)
        tokens = torch.cat((cls, patches), dim=1) + v.positional_embedding.to(patches.dtype)
        tokens = v.ln_pre(tokens).transpose(0, 1)
        for block in self.blocks[:-1]:
            tokens = block(tokens)
        block = self.blocks[-1]
        native_cls = block(tokens)[0]
        native = F.normalize((v.ln_post(native_cls) @ v.proj).float(), dim=-1)

        # With incoming patch values silenced, the CLS self-weight still
        # depends on all 50 keys. Preserve its original softmax denominator.
        x = block.ln_1(tokens).transpose(0, 1)
        wq, wk, wv = block.attn.in_proj_weight.chunk(3, dim=0)
        bq, bk, bv = block.attn.in_proj_bias.chunk(3, dim=0)
        query = F.linear(x[:, 0], wq, bq).reshape(-1, 12, 64)
        keys = F.linear(x, wk, bk).reshape(-1, 50, 12, 64)
        self_v = F.linear(x[:, 0], wv, bv).reshape(-1, 12, 64)
        logits = torch.einsum("bhd,bnhd->bhn", query.float(), keys.float()) / 8
        self_weight = logits.softmax(-1)[:, :, :1]
        message = (self_weight * self_v.float()).reshape(-1, 768).to(x.dtype)
        h = tokens[0] + F.linear(message, block.attn.out_proj.weight, block.attn.out_proj.bias)
        muted_cls = h + block.mlp(block.ln_2(h))
        reference = (v.ln_post(muted_cls) @ v.proj).float()
        return native, reject_reference(native, reference)

    def forward(self, pixels):
        return self.encode_with_baseline(pixels)[1]
