"""Fixed reference CLS replacement, with an isolated query-routing control."""
import math
import torch
from torch.nn.functional import linear, normalize


class ContentFreeReadout:
    names = ('native', 'blank_cls', 'blank_query_only')

    def __init__(self, model):
        self.model = model
        self.block = model.visual.transformer.resblocks[-1]
        self.handle = self.block.register_forward_pre_hook(self.capture)
        device = model.visual.proj.device
        mean = torch.tensor([.48145466, .4578275, .40821073], device=device)[None, :, None, None]
        std = torch.tensor([.26862954, .26130258, .27577711], device=device)[None, :, None, None]
        model.encode_image((torch.ones(1, 3, 224, 224, device=device) - mean) / std)
        self.blank = self.incoming[0:1].clone()

    def capture(self, module, args):
        self.incoming = args[0].detach()

    def finish(self, x):
        return normalize(self.model.visual.ln_post(x) @ self.model.visual.proj, dim=-1)

    @torch.inference_mode()
    def __call__(self, pixels):
        native = normalize(self.model.encode_image(pixels), dim=-1)
        incoming = self.incoming
        b = self.block
        replay = self.finish(b(incoming)[0])
        changed = torch.cat((self.blank.expand(-1, incoming.shape[1], -1), incoming[1:]), 0)
        blank_cls = self.finish(b(changed)[0])
        x = b.ln_1(incoming)
        length, batch, width = x.shape
        att = b.attn
        heads, dim = att.num_heads, width // att.num_heads
        def reshape(v):
            return v.permute(1, 0, 2).reshape(batch, length, heads, dim).permute(0, 2, 1, 3)
        q, k, v = map(reshape, linear(x, att.in_proj_weight, att.in_proj_bias).chunk(3, -1))
        blank_q = linear(b.ln_1(self.blank), att.in_proj_weight[:width], att.in_proj_bias[:width])
        blank_q = blank_q.reshape(1, 1, heads, dim).permute(0, 2, 1, 3)
        def route(query):
            p = (query @ k.transpose(-1, -2) / math.sqrt(dim)).softmax(-1)
            values = (p @ v).squeeze(2).reshape(batch, width)
            h = incoming[0] + linear(values, att.out_proj.weight, att.out_proj.bias)
            h = h + b.mlp(b.ln_2(h))
            return self.finish(h), p[..., 0].mean(1).squeeze(-1)
        routed_native, native_self = route(q[:, :, :1])
        query_only, changed_self = route(blank_q)
        errors = dict(native_forward=float((native - replay).abs().max()),
                      native_qkv=float((native - routed_native).abs().max()))
        assert max(errors.values()) < 2e-6, errors
        return dict(native=native, blank_cls=blank_cls, blank_query_only=query_only), errors, dict(
            native_self=native_self, blank_query_self=changed_self)

    def close(self):
        self.handle.remove()
