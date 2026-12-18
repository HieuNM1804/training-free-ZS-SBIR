"""Inductive inference for a single RGB image. R and z are separate methods."""
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from baselines.text601_k8_sum.native_clip import build_model
from tf_sbir.data import CLIP_MEAN, CLIP_STD
from tf_sbir.text_visual_fusion import CHECKPOINT_SHA, check_file
from tf_sbir.static_patch_read import filters
from .refine_descriptor import ReferenceMeasure


def pixels(path):
    with Image.open(Path(path)) as im:
        rgb = im.convert('RGB').resize((224, 224), Image.Resampling.BILINEAR)
        return torch.from_numpy(np.array(rgb, dtype=np.uint8))


class FrozenRGB:
    @torch.inference_mode()
    def __init__(self, checkpoint, method, device='cuda'):
        if method not in ('R', 'z'):
            raise ValueError('Choose one descriptor R or z')
        check_file(checkpoint, CHECKPOINT_SHA)
        clip = build_model(torch.jit.load(str(checkpoint), map_location='cpu').state_dict())
        clip = clip.float().eval().requires_grad_(False).to(device)
        self.visual = clip.visual
        self.blocks = list(self.visual.transformer.resblocks.children())
        self.method = method
        self.mean, self.std = (torch.tensor(a, device=device)[:, None, None]
                               for a in (CLIP_MEAN, CLIP_STD))
        if method == 'z':
            self.reference = ReferenceMeasure.from_clip_text(clip)
        else:
            self.bank = filters(self)
            self.i, self.j = torch.triu_indices(512, 512, device=device)
            self.scale = (1 + (self.i != self.j).double()).sqrt()

    @torch.inference_mode()
    def __call__(self, rgb, role):
        if role not in ('sketch', 'photo'):
            raise ValueError('Expected sketch or photo')
        if rgb.dtype != torch.uint8 or rgb.ndim not in (3, 4) or rgb.shape[-3:] != (224, 224, 3):
            raise ValueError('Expected uint8 RGB [224,224,3] with optional batch dimension')
        v = self.visual
        x = rgb.reshape(-1, 224, 224, 3).to(v.proj.device)
        x = x.permute(0, 3, 1, 2).contiguous().float() / 255
        t = v.conv1((x - self.mean) / self.std).flatten(2).transpose(1, 2)
        cls = v.class_embedding.expand(len(t), 1, -1)
        t = v.ln_pre(torch.cat((cls, t), 1) + v.positional_embedding).transpose(0, 1)
        for layer in self.blocks[:-1]:
            t = layer(t)
        if self.method == 'z':
            cls = F.normalize(v.ln_post(self.blocks[-1](t)[0]) @ v.proj, dim=-1)
            result = self.reference.descriptor(cls, role)
        else:
            result = self._moment(t[1:])
        return result[0] if rgb.ndim == 3 else result

    def _moment(self, patches):
        last = self.blocks[-1]
        t = last.ln_1(patches).transpose(0, 1)
        weights = F.linear(t, self.bank).transpose(1, 2).softmax(-1)
        values = F.linear(t, last.attn.in_proj_weight.chunk(3)[2])
        values = values.view(len(t), 49, 12, 64).transpose(1, 2)
        messages = (values.double() * weights.double()[..., None]).transpose(1, 2).flatten(2)
        o = F.linear(messages, last.attn.out_proj.weight.double())
        t = (o - o.mean(-1, keepdim=True)) * self.visual.ln_post.weight.double()
        z = t @ self.visual.proj.double()
        norm = z.norm(dim=2)
        y = z / torch.where(norm > 0, norm, 1.).sqrt().unsqueeze(-1)
        packed = (y.mT @ y)[:, self.i, self.j]
        return F.normalize(packed.sign() * packed.abs().sqrt() * self.scale, dim=-1).float()
