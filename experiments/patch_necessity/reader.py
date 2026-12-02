"""Finite value-message interventions, retaining the exact frozen nonlinear tail."""
import math
import torch
from torch.nn.functional import linear, normalize, max_pool2d


class PatchNecessity:
    def __init__(self, model):
        self.model = model
        self.block = model.visual.transformer.resblocks[-1]
        self.handle = self.block.register_forward_pre_hook(self.capture)

    def capture(self, module, args):
        self.incoming = args[0].detach()

    @torch.inference_mode()
    def __call__(self, pixels):
        model, block = self.model, self.block
        native = normalize(model.encode_image(pixels).float(), dim=-1)
        incoming = self.incoming
        x = block.ln_1(incoming)
        length, batch, width = x.shape
        attn = block.attn
        heads, dim = attn.num_heads, width // attn.num_heads
        def reshape(v):
            return v.permute(1, 0, 2).reshape(batch, length, heads, dim).permute(0, 2, 1, 3)
        q, k, v = map(reshape, linear(x, attn.in_proj_weight, attn.in_proj_bias).chunk(3, -1))
        a = (q[:, :, :1] @ k.transpose(-1, -2) / math.sqrt(dim)).softmax(-1).squeeze(2)
        value_bias = attn.in_proj_bias[2 * width:]
        content = v - value_bias.reshape(1, heads, 1, dim)
        weighted = (a[..., None] * content).permute(0, 2, 1, 3).reshape(batch, length, width)
        messages = linear(weighted, attn.out_proj.weight, None)
        affine = linear(value_bias, attn.out_proj.weight, attn.out_proj.bias)
        native_attention = block.attention(x)[0]
        attention_error = float((messages.sum(1) + affine - native_attention).abs().max())
        assert attention_error < 1e-4, attention_error
        intermediate = incoming[0] + native_attention
        def finish(h):
            h = h + block.mlp(block.ln_2(h))
            return normalize((model.visual.ln_post(h) @ model.visual.proj).float(), dim=-1)
        replay = finish(intermediate)
        replay_error = float((native - replay).abs().max())
        assert replay_error < 2e-6, replay_error
        removed = finish(intermediate[:, None] - messages[:, 1:])
        zero_error = float((finish(intermediate - torch.zeros_like(intermediate)) - replay).abs().max())
        assert zero_error == 0., zero_error
        mean = pixels.new_tensor([.48145466, .4578275, .40821073])[None, :, None, None]
        std = pixels.new_tensor([.26862954, .26130258, .27577711])[None, :, None, None]
        ink = (1 - (pixels * std + mean).clamp(0, 1)).amax(1, keepdim=True)
        occupied = max_pool2d(ink, 32, stride=32).flatten(1) > (1 / 255 + 1e-6)
        return dict(native=native, removed=removed, occupied=occupied,
                    patch_attention=a[:, :, 1:].mean(1),
                    replay_error=replay_error, attention_error=attention_error, zero_error=zero_error)

    def close(self):
        self.handle.remove()
