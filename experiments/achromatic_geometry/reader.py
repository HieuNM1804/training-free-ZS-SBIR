"""Paired raw-channel projection and read-only frozen visual-state measurements."""
import torch
from torch.nn.functional import normalize


class Reader:
    def __init__(self, model):
        self.model = model
        self.mean = torch.tensor([.48145466, .4578275, .40821073], device='cuda')[None, :, None, None]
        self.std = torch.tensor([.26862954, .26130258, .27577711], device='cuda')[None, :, None, None]
        self.handles = []
        self.states = {}
        self.handles.append(model.visual.conv1.register_forward_hook(self.capture('conv', 'conv')))
        self.handles.append(model.visual.ln_pre.register_forward_hook(self.capture('ln_pre', 'batch')))
        for i, block in enumerate(model.visual.transformer.resblocks):
            self.handles.append(block.register_forward_hook(self.capture('block' + str(i + 1), 'sequence')))

    def capture(self, name, layout):
        def hook(module, args, out):
            if layout == 'conv':
                value = out.flatten(2).transpose(1, 2)
            elif layout == 'sequence':
                value = out.transpose(0, 1)
            else:
                value = out
            self.states[name] = value.clone()
        return hook

    def encode(self, pixels):
        self.states = {}
        features = normalize(self.model.encode_image(pixels), dim=-1)
        return features, self.states

    def gray(self, pixels):
        rgb = pixels * self.std + self.mean
        achromatic = rgb.mean(1, keepdim=True).expand_as(rgb)
        return (achromatic - self.mean) / self.std

    @torch.inference_mode()
    def __call__(self, pixels):
        gray = self.gray(pixels)
        native, original_states = self.encode(pixels)
        removed, gray_states = self.encode(gray)
        rgb = pixels * self.std + self.mean
        gray_rgb = gray * self.std + self.mean
        chroma = rgb - rgb.mean(1, keepdim=True)
        residual = torch.nn.functional.conv2d(chroma / self.std, self.model.visual.conv1.weight,
                                             stride=32).flatten(2).transpose(1, 2)
        difference = original_states['conv'] - gray_states['conv']
        checks = dict(
            projection_idempotence=float((self.gray(gray) - gray).abs().max()),
            raw_mean_preserved=float((rgb.mean(1) - gray_rgb.mean(1)).abs().max()),
            conv_linear_residual=float((difference - residual).abs().max()),
            normalized_chroma_identity=float((pixels - gray - chroma / self.std).abs().max()),
        )
        # Cancellation of separately accumulated float32 convolutions is not an
        # absolute-error identity. Audit the same linear map in float64 on the
        # first image of every batch; retain float32 discrepancies as measurements.
        weight64 = self.model.visual.conv1.weight.double()
        first64, second64 = pixels[:1].double(), gray[:1].double()
        conv64 = lambda x: torch.nn.functional.conv2d(x, weight64, stride=32)
        checks['conv_linear_float64'] = float((conv64(first64) - conv64(second64) - conv64(first64 - second64)).abs().max())
        assert checks['projection_idempotence'] < 1e-6
        assert checks['raw_mean_preserved'] < 2e-7
        assert checks['normalized_chroma_identity'] < 1e-6
        assert checks['conv_linear_float64'] < 1e-10
        signals = dict(chromatic_energy=chroma.square().mean((1, 2, 3)),
                       raw_channel_disagreement=chroma.abs().amax((1, 2, 3)),
                       final_cosine=(native * removed).sum(-1))
        for key, first in original_states.items():
            second = gray_states[key]
            groups = [('patch', first, second)] if key == 'conv' else [
                ('patch', first[:, 1:], second[:, 1:]), ('cls', first[:, :1], second[:, :1])]
            for role, a, b in groups:
                signals[key + '_' + role + '_cosine'] = (normalize(a, dim=-1) * normalize(b, dim=-1)).sum(-1).mean(-1)
                signals[key + '_' + role + '_relative_change'] = (a - b).norm(dim=-1).mean(-1) / a.norm(dim=-1).mean(-1).clamp_min(1e-20)
        return dict(native=native, gray=removed), signals, checks

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.states = {}


@torch.inference_mode()
def weight_geometry(model):
    std = torch.tensor([.26862954, .26130258, .27577711], device='cuda', dtype=torch.float64)
    a = model.visual.conv1.weight.double().flatten(2) / std[None, :, None]
    rgb = a.flatten(1)
    gray = a.sum(1) / (3. ** .5)
    cg, cr = gray @ gray.T, rgb @ rgb.T
    eig, vec = torch.linalg.eigh(cr)
    assert float(eig.min()) > 0
    inverse = (vec * eig.rsqrt()) @ vec.T
    relative = inverse @ cg @ inverse
    relative = torch.linalg.eigvalsh((relative + relative.T) / 2)
    assert float(relative.min()) > -1e-10 and float(relative.max()) < 1 + 1e-10
    singular = {name: torch.linalg.svdvals(x) for name, x in [('rgb', rgb), ('achromatic', gray)]}
    report = {}
    for name, values in singular.items():
        matrix = rgb if name == 'rgb' else gray
        tol = float(values[0]) * max(matrix.shape) * torch.finfo(torch.float64).eps
        energy = values.square()
        report[name] = dict(shape=list(matrix.shape), numerical_rank=int((values > tol).sum()), rank_tolerance=tol,
                            singular_min=float(values[-1]), singular_max=float(values[0]),
                            condition=float(values[0] / values[-1]),
                            participation_ratio=float(energy.sum().square() / energy.square().sum()))
    report['isotropic_gray_fraction'] = float(cg.trace() / cr.trace())
    report['generalized_variance_quantiles'] = torch.quantile(relative, torch.tensor([0., .01, .1, .25, .5, .75, .9, .99, 1.], device='cuda', dtype=torch.float64)).tolist()
    report['interpretation'] = 'Weight-only orthogonal channel geometry under isotropic raw pixel variation; not natural-image covariance or causal performance evidence.'
    return report
