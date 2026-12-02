"""Individual interventions with the downstream final MLP recomputed."""
import math
import torch
from torch.nn.functional import linear, normalize, max_pool2d


class LastBlockCausal:
    names = ('native', 'no_final_mlp', 'no_attention_affine_bias',
             'no_cls_self_value', 'no_blank_value', 'no_ink_value', 'no_ln_post_bias')

    def __init__(self, model):
        self.model = model
        self.block = model.visual.transformer.resblocks[-1]
        self.handle = self.block.register_forward_pre_hook(self.capture)

    def capture(self, module, args):
        self.incoming = args[0].detach()

    @torch.inference_mode()
    def __call__(self, pixels):
        visual = self.model.visual
        native = normalize(self.model.encode_image(pixels).float(), dim=-1)
        incoming = self.incoming
        x = self.block.ln_1(incoming)
        length, batch, width = x.shape
        attn = self.block.attn
        heads, dim = attn.num_heads, width // attn.num_heads
        def reshape(z):
            return z.permute(1, 0, 2).reshape(batch, length, heads, dim).permute(0, 2, 1, 3)
        q, k, v = map(reshape, linear(x, attn.in_proj_weight, attn.in_proj_bias).chunk(3, -1))
        alpha = (q[:, :, :1] @ k.transpose(-1, -2) / math.sqrt(dim)).softmax(-1).squeeze(2)
        value_bias = attn.in_proj_bias[2 * width:]
        v = v - value_bias.reshape(1, heads, 1, dim)
        affine = linear(value_bias, attn.out_proj.weight, attn.out_proj.bias)
        mean = pixels.new_tensor([.48145466, .4578275, .40821073])[None, :, None, None]
        std = pixels.new_tensor([.26862954, .26130258, .27577711])[None, :, None, None]
        ink = (1 - (pixels * std + mean).clamp(0, 1)).amax(1, keepdim=True)
        blank = max_pool2d(ink, 32, stride=32).flatten(1) <= (1 / 255 + 1e-6)
        masks = {'no_cls_self_value': torch.zeros(batch, length, device=x.device),
                 'no_blank_value': torch.cat([blank.new_zeros((batch, 1)), blank], 1),
                 'no_ink_value': torch.cat([blank.new_zeros((batch, 1)), ~blank], 1)}
        masks['no_cls_self_value'][:, 0] = 1
        removed = {'no_attention_affine_bias': affine[None].expand(batch, -1)}
        for name, mask in masks.items():
            value = torch.einsum('bhn,bhnd->bhd', alpha * mask[:, None], v).reshape(batch, width)
            removed[name] = linear(value, attn.out_proj.weight, None)
        reconstructed = sum(removed[name] for name in masks) + affine
        native_attention = self.block.attention(x)[0]
        attention_error = float((native_attention-reconstructed).abs().max())
        assert attention_error < 1e-4, attention_error
        intermediate = incoming[0] + native_attention
        hidden = intermediate + self.block.mlp(self.block.ln_2(intermediate))
        def project(h):
            return normalize((visual.ln_post(h) @ visual.proj).float(), dim=-1)
        control_error = float((project(hidden)-native).abs().max())
        assert control_error < 2e-6, control_error
        features = {'native': native, 'no_final_mlp': project(intermediate)}
        for name, value in removed.items():
            changed = intermediate - value
            changed = changed + self.block.mlp(self.block.ln_2(changed))
            features[name] = project(changed)
        features['no_ln_post_bias'] = normalize(((visual.ln_post(hidden)-visual.ln_post.bias) @ visual.proj).float(), dim=-1)
        assert set(features) == set(self.names)
        return features, dict(attention_error=attention_error, control_error=control_error)

    def close(self):
        self.handle.remove()
