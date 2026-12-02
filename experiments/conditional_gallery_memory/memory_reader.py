"""Use native QKV weights for candidate-conditioned CLS memory reads."""
import math
import torch
from torch.nn.functional import linear, normalize


class ConditionalMemory:
    def __init__(self, model):
        self.model = model
        self.block = model.visual.transformer.resblocks[-1]
        self.handle = self.block.register_forward_pre_hook(self.capture)

    def capture(self, module, args): self.incoming = args[0].detach()

    def finish(self, residual, values):
        b = self.block
        shape = values.shape[:-2]
        attention = linear(values.reshape(*shape, -1), b.attn.out_proj.weight, b.attn.out_proj.bias)
        h = residual + attention
        h = h + b.mlp(b.ln_2(h))
        return normalize((self.model.visual.ln_post(h) @ self.model.visual.proj).float(), dim=-1)

    @torch.inference_mode()
    def encode(self, pixels):
        native = normalize(self.model.encode_image(pixels).float(), dim=-1)
        incoming = self.incoming
        x = self.block.ln_1(incoming)
        length, batch, width = x.shape
        attn = self.block.attn; heads = attn.num_heads; dim = width // heads
        def reshape(v):
            return v.permute(1, 0, 2).reshape(batch, length, heads, dim).permute(0, 2, 1, 3)
        q, k, v = map(reshape, linear(x, attn.in_proj_weight, attn.in_proj_bias).chunk(3, -1))
        logits = (q[:, :, :1] @ k.transpose(-1, -2) / math.sqrt(dim)).squeeze(2)
        a = logits.softmax(-1)
        data = dict(native=native, residual=incoming[0], query=q[:, :, 0], key=k[:, :, 1:],
                    value=v[:, :, 1:], self_value=v[:, :, 0], self_mass=a[:, :, :1],
                    patch_weights=logits[:, :, 1:].softmax(-1))
        patch_read = torch.einsum('bhn,bhnd->bhd', data['patch_weights'], data['value'])
        values = data['self_mass'] * data['self_value'] + (1-data['self_mass']) * patch_read
        replay = self.finish(data['residual'], values)
        error = float((replay - native).abs().max())
        assert error < 2e-6, error
        return data, error

    @torch.inference_mode()
    def read(self, sketch, photo, donor_control=False):
        if donor_control:
            patch = torch.einsum('ghn,ghnd->ghd', photo['patch_weights'], photo['value'])[None]
        else:
            weights = (torch.einsum('qhd,ghnd->qghn', sketch['query'], photo['key']) /
                       math.sqrt(sketch['query'].shape[-1])).softmax(-1)
            patch = torch.einsum('qghn,ghnd->qghd', weights, photo['value'])
        a0 = sketch['self_mass'][:, None]
        values = a0 * sketch['self_value'][:, None] + (1-a0) * patch
        return self.finish(sketch['residual'][:, None], values)

    def close(self): self.handle.remove()

    @torch.inference_mode()
    def read_gallery(self, sketch, photo):
        weights = (torch.einsum('qhd,ghnd->qghn', sketch['query'], photo['key']) /
                   math.sqrt(sketch['query'].shape[-1])).softmax(-1)
        patch = torch.einsum('qghn,ghnd->qghd', weights, photo['value'])
        a0 = photo['self_mass'][None]
        values = a0 * photo['self_value'][None] + (1-a0) * patch
        return self.finish(photo['residual'][None], values)
