"""Fixed position reassignment with corresponding-content layer diagnostics."""
import torch
from torch.nn.functional import normalize


class LayoutEvidence:
    def __init__(self, model):
        self.model = model
        self.visual = model.visual
        device = self.visual.positional_embedding.device
        self.permutation = torch.randperm(49, generator=torch.Generator().manual_seed(137)).to(device)
        self.inverse = self.permutation.argsort()
        p = self.visual.positional_embedding
        self.positions = {
            'native': p,
            'permuted': torch.cat((p[:1], p[1:][self.permutation])),
            'inverse': torch.cat((p[:1], p[1:][self.inverse])),
        }

    def tokens(self, pixels):
        x = self.visual.conv1(pixels)
        return x.reshape(len(x), x.shape[1], -1).permute(0, 2, 1)

    def read(self, tokens, position):
        v = self.visual
        cls = v.class_embedding.to(tokens.dtype) + torch.zeros(
            len(tokens), 1, tokens.shape[-1], device=tokens.device, dtype=tokens.dtype)
        x = v.ln_pre(torch.cat((cls, tokens), 1) + position).permute(1, 0, 2)
        states = [x.permute(1, 0, 2)]
        for block in v.transformer.resblocks:
            x = block(x)
            states.append(x.permute(1, 0, 2))
        feature = normalize(v.ln_post(x.permute(1, 0, 2)[:, 0]) @ v.proj, dim=-1)
        return feature, states

    def profile(self, left, right):
        v = self.visual
        rows = {name: [] for name in ('patch_raw', 'patch_centered', 'patch_projected',
                                      'cls_raw', 'cls_centered', 'cls_projected')}
        for a, b in zip(left, right):
            variants = {
                'raw': (a, b),
                'centered': (a - a.mean(-1, keepdim=True), b - b.mean(-1, keepdim=True)),
                'projected': (v.ln_post(a) @ v.proj, v.ln_post(b) @ v.proj),
            }
            for name, (x, y) in variants.items():
                agreement = (normalize(x, dim=-1) * normalize(y, dim=-1)).sum(-1)
                rows['patch_' + name].append(agreement[:, 1:].mean(-1))
                rows['cls_' + name].append(agreement[:, 0])
        return {name: torch.stack(values, -1) for name, values in rows.items()}

    @torch.inference_mode()
    def verify(self, pixels):
        tokens = self.tokens(pixels)
        a, states = self.read(tokens, self.positions['native'])
        native = normalize(self.model.encode_image(pixels), dim=-1)
        b, moved = self.read(tokens[:, self.permutation], self.positions['permuted'])
        errors = dict(native_forward=float((a - native).abs().max()),
                      joint_permutation_cls=float((a - b).abs().max()))
        perm = torch.cat((self.permutation.new_zeros(1), 1 + self.permutation))
        errors['joint_permutation_all_states'] = max(
            float((x[:, perm] - y).abs().max()) for x, y in zip(states, moved))
        mean = pixels.new_tensor([.48145466, .4578275, .40821073])[None, :, None, None]
        std = pixels.new_tensor([.26862954, .26130258, .27577711])[None, :, None, None]
        white = torch.ones_like(pixels[:2])
        wt = self.tokens((white - mean) / std)
        w, _ = self.read(wt, self.positions['native'])
        for name in ('permuted', 'inverse'):
            f, _ = self.read(wt, self.positions[name])
            errors['white_' + name] = float((f - w).abs().max())
        assert errors['native_forward'] < 2e-6, errors
        assert errors['joint_permutation_cls'] < 2e-6, errors
        assert errors['joint_permutation_all_states'] < 2e-4, errors
        assert max(errors['white_permuted'], errors['white_inverse']) < 2e-6, errors
        return errors

    @torch.inference_mode()
    def __call__(self, pixels):
        tokens = self.tokens(pixels)
        native, states = self.read(tokens, self.positions['native'])
        features, profiles = {'native': native}, {}
        for name in ('permuted', 'inverse'):
            features[name], changed = self.read(tokens, self.positions[name])
            profiles[name] = self.profile(states, changed)
        return features, profiles
