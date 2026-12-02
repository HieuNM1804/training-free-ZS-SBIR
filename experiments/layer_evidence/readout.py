"""Exact direct contributions; observe the native forward pass without editing it."""
import math
import torch
from torch.nn.functional import linear, normalize, max_pool2d


class LayerEvidence:
    def __init__(self, model):
        self.model = model
        self.layers = list(model.visual.transformer.resblocks)
        self.handles = []
        self.state = {}
        self.component_names = ['initial_cls'] + [
            f'layer_{i+1:02d}_{part}' for i in range(len(self.layers))
            for part in ['attention', 'mlp']] + ['ln_post_bias']
        for i, block in enumerate(self.layers):
            self.handles.append(block.register_forward_pre_hook(self.pre_hook(i)))
            self.handles.append(block.attn.register_forward_hook(self.attn_hook(i)))
            self.handles.append(block.mlp.register_forward_hook(self.mlp_hook(i)))
            self.handles.append(block.register_forward_hook(self.out_hook(i)))

    def pre_hook(self, i):
        def capture(module, args):
            self.state[i] = {'incoming': args[0][0].detach()}
        return capture

    def attn_hook(self, i):
        def capture(module, args, output):
            x = args[0]
            length, batch, width = x.shape
            heads = module.num_heads
            dim = width // heads
            def reshape(z):
                return z.permute(1, 0, 2).reshape(batch, length, heads, dim).permute(0, 2, 1, 3)
            q, k, v = map(reshape, linear(x, module.in_proj_weight, module.in_proj_bias).chunk(3, -1))
            alpha = (q[:, :, :1] @ k.transpose(-1, -2) / math.sqrt(dim)).softmax(-1).squeeze(2)
            value_bias = module.in_proj_bias[2 * width:]
            constant = linear(value_bias, module.out_proj.weight, module.out_proj.bias)
            values = v - value_bias.reshape(1, heads, 1, dim)
            reconstructed = linear(torch.einsum('bhn,bhnd->bhd', alpha, values).reshape(batch, width),
                                   module.out_proj.weight, None) + constant
            observed = output[0][0]
            error = float((reconstructed - observed).abs().max())
            assert error < 1e-4, (i, error)
            self.state[i].update(attention=observed.detach(), alpha=alpha.detach(),
                                 values=values.detach(), constant=constant.detach(), reconstruction_error=error)
        return capture

    def mlp_hook(self, i):
        def capture(module, args, output):
            self.state[i]['mlp'] = output[0].detach()
        return capture

    def out_hook(self, i):
        def capture(module, args, output):
            self.state[i]['out'] = output[0].detach()
            patches = output[1:].permute(1, 0, 2).float()
            width = patches.shape[-1]
            norm = patches.norm(dim=-1)
            hoyer = (math.sqrt(width) - patches.abs().sum(-1) / norm.clamp_min(1e-20)) / (math.sqrt(width) - 1)
            self.state[i]['token_statistics'] = torch.stack([
                norm.mean(1), norm.max(1).values, hoyer.mean(1), hoyer.max(1).values,
                (hoyer > .4).float().mean(1)], -1)
        return capture

    @torch.inference_mode()
    def __call__(self, pixels):
        self.state.clear()
        visual = self.model.visual
        native = normalize(self.model.encode_image(pixels).float(), dim=-1)
        final = self.state[len(self.layers) - 1]['out'].float()
        self.denominator = (final.var(-1, unbiased=False, keepdim=True) + visual.ln_post.eps).sqrt()
        raw_output = visual.ln_post(final) @ visual.proj
        self.output_norm = raw_output.norm(dim=-1, keepdim=True)
        assert float((normalize(raw_output, dim=-1) - native).abs().max()) < 2e-6
        raw = [self.state[0]['incoming']]
        intermediate = []
        for i in range(len(self.layers)):
            raw.extend([self.state[i]['attention'], self.state[i]['mlp']])
            intermediate.append(normalize(visual.ln_post(self.state[i]['out']) @ visual.proj, dim=-1))
        raw = torch.stack(raw, 1)
        centered = raw - raw.mean(-1, keepdim=True)
        components = (centered * visual.ln_post.weight / self.denominator[:, None]) @ visual.proj
        components = components / self.output_norm[:, None]
        bias = (visual.ln_post.bias @ visual.proj)[None, :] / self.output_norm
        components = torch.cat([components, bias[:, None]], 1)
        error = float((components.sum(1) - native).abs().max())
        assert error < 3e-6, error
        mean = pixels.new_tensor([.48145466, .4578275, .40821073])[None, :, None, None]
        std = pixels.new_tensor([.26862954, .26130258, .27577711])[None, :, None, None]
        ink = (1 - (pixels * std + mean).clamp(0, 1)).amax(1, keepdim=True)
        self.blank = max_pool2d(ink, 32, stride=32).flatten(1) <= (1 / 255 + 1e-6)
        return dict(native=native, components=components, intermediate=torch.stack(intermediate, 1),
                    token_statistics=torch.stack([self.state[i]['token_statistics'] for i in range(len(self.layers))], 1),
                    blank_fraction=self.blank.float().mean(1), decomposition_error=error,
                    attention_reconstruction_error=max(s['reconstruction_error'] for s in self.state.values()))

    @torch.inference_mode()
    def spatial_margin(self, direction, attention_margins):
        """Attribute a diagnostic text difference; never feed labels into an encoder."""
        visual = self.model.visual
        hidden_direction = (direction @ visual.proj.T) * visual.ln_post.weight
        hidden_direction = hidden_direction - hidden_direction.mean(-1, keepdim=True)
        hidden_direction = hidden_direction / self.denominator / self.output_norm
        groups, heads, blank_attention = [], [], []
        max_error = 0.
        for i, block in enumerate(self.layers):
            record = self.state[i]
            batch, count, _, dim = record['values'].shape
            vd = (hidden_direction @ block.attn.out_proj.weight).reshape(batch, count, dim)
            contributions = torch.einsum('bhnd,bhd->bhn', record['values'], vd) * record['alpha']
            blank = self.blank[:, None, :]
            blank_value = (contributions[:, :, 1:] * blank).sum((1, 2))
            ink_value = (contributions[:, :, 1:] * ~blank).sum((1, 2))
            cls_value = contributions[:, :, 0].sum(1)
            bias_value = (record['constant'] * hidden_direction).sum(-1)
            row = torch.stack([blank_value, ink_value, cls_value, bias_value], -1)
            error = float((row.sum(-1) - attention_margins[:, i]).abs().max())
            assert error < 5e-6, (i, error)
            max_error = max(max_error, error)
            groups.append(row)
            heads.append(contributions.sum(-1))
            blank_attention.append((record['alpha'][:, :, 1:] * blank).sum(-1))
        return dict(spatial=torch.stack(groups, 1), heads=torch.stack(heads, 1),
                    blank_attention=torch.stack(blank_attention, 1), spatial_margin_error=max_error)

    def close(self):
        for handle in self.handles:
            handle.remove()
