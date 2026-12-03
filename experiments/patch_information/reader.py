"""Frozen B/32 stem information audit; no labels or dataset state are inputs."""
import torch
import torch.nn.functional as F


class Reader:
    modes = ('native', 'overlap', 'interpolated_tokens', 'overlap_row_only')
    axes = ('null_pixel_energy_fraction', 'new_token_null_energy_fraction',
            'new_token_interpolation_error_fraction', 'row_pixels_outside_unit_interval',
            'overlap_native_cosine', 'overlap_row_cosine')

    def __init__(self, model):
        self.v = model.visual
        self.mean = torch.tensor([.48145466, .4578275, .40821073], device='cuda')[None, :, None, None]
        self.std = torch.tensor([.26862954, .26130258, .27577711], device='cuda')[None, :, None, None]
        # Raw-RGB contrast coordinates: conv(normalize(white + d)) = conv(white) + A d.
        a = (self.v.conv1.weight.detach().cpu().double() /
             self.std.cpu().double()).flatten(1)
        _, singular, basis = torch.linalg.svd(a, full_matrices=False)
        assert a.shape == (768, 3072) and singular[-1] > 1e-10
        self.basis64 = basis.cuda()
        self.basis = self.basis64.float()
        self.geometry = dict(rank=768, input_dimensions=3072,
            singular_min=float(singular[-1]), singular_max=float(singular[0]),
            condition=float(singular[0] / singular[-1]),
            orthogonality_error=float((basis @ basis.T - torch.eye(768)).abs().max()),
            kernel_reconstruction_error=float((a @ basis.T @ basis - a).abs().max()))
        assert self.geometry['orthogonality_error'] < 1e-11
        assert self.geometry['kernel_reconstruction_error'] < 1e-10
        p = self.v.positional_embedding.detach()
        grid = p[1:].T.reshape(1, 768, 7, 7)
        dense = F.interpolate(grid, size=(13, 13), mode='bilinear', align_corners=True)
        dense[:, :, ::2, ::2] = grid
        self.position = torch.cat((p[:1], dense.flatten(2).squeeze(0).T))
        self.new = torch.ones((13, 13), dtype=torch.bool, device='cuda')
        self.new[::2, ::2] = False
        self.white = (torch.ones((1, 3, 224, 224), device='cuda') - self.mean) / self.std
        self.white_stem = F.conv2d(self.white, self.v.conv1.weight, stride=16)

    def read(self, stem, position):
        z = stem.flatten(2).permute(0, 2, 1)
        cls = self.v.class_embedding[None, None].expand(len(z), 1, -1)
        z = self.v.ln_pre(torch.cat((cls, z), dim=1) + position)
        z = self.v.transformer(z.permute(1, 0, 2)).permute(1, 0, 2)
        return F.normalize(self.v.ln_post(z[:, 0]) @ self.v.proj, dim=-1)

    @torch.inference_mode()
    def __call__(self, x, verify=False):
        assert x.shape[1:] == (3, 224, 224) and not torch.is_grad_enabled()
        raw = x * self.std + self.mean
        patches = F.unfold(raw - 1., kernel_size=32, stride=32).transpose(1, 2)
        row = (patches @ self.basis.T) @ self.basis
        null = patches - row
        row_pixels = F.fold(row.transpose(1, 2), (224, 224), kernel_size=32, stride=32) + 1.
        row_x = (row_pixels - self.mean) / self.std
        native = self.v.conv1(x)
        overlap = F.conv2d(x, self.v.conv1.weight, stride=16)
        row_overlap = F.conv2d(row_x, self.v.conv1.weight, stride=16)
        interp = F.interpolate(native, size=(13, 13), mode='bilinear', align_corners=True)
        errors = dict(native_nodes_raw_overlap=float((overlap[:, :, ::2, ::2] - native).abs().max()),
                      native_nodes_row_overlap=float((row_overlap[:, :, ::2, ::2] - native).abs().max()),
                      native_nodes_interpolated=float((interp[:, :, ::2, ::2] - native).abs().max()))
        assert max(errors.values()) < 2e-4, errors
        # All three dense arms share exactly the original 49 patch tokens and positions.
        for stem in (overlap, row_overlap, interp):
            stem[:, :, ::2, ::2] = native
            assert torch.equal(stem[:, :, ::2, ::2], native)
        features = dict(native=self.read(native, self.v.positional_embedding),
                        overlap=self.read(overlap, self.position),
                        interpolated_tokens=self.read(interp, self.position),
                        overlap_row_only=self.read(row_overlap, self.position))
        def energy(z): return z.double().flatten(1).square().sum(-1)
        denominator = energy((overlap - self.white_stem)[:, :, self.new]).clamp_min(1e-30)
        obs = torch.stack((energy(null) / energy(patches).clamp_min(1e-30),
            energy((overlap - row_overlap)[:, :, self.new]) / denominator,
            energy((overlap - interp)[:, :, self.new]) / denominator,
            ((row_pixels < 0) | (row_pixels > 1)).double().flatten(1).mean(-1),
            (features['overlap'] * features['native']).sum(-1).double(),
            (features['overlap'] * features['overlap_row_only']).sum(-1).double()), dim=-1)
        if verify:
            model_native = F.normalize(self.v(x), dim=-1)
            errors['native_model'] = float((features['native'] - model_native).abs().max())
            row_native = self.read(self.v.conv1(row_x), self.v.positional_embedding)
            errors['row_native_feature'] = float((row_native - features['native']).abs().max())
            errors['row_native_cosine_error'] = float((1-F.cosine_similarity(
                row_native.double(), features['native'].double(), dim=-1)).abs().max())
            direct64 = (patches[:1].double() @ self.basis64.T) @ self.basis64
            errors['float_projection'] = float((direct64 - row[:1].double()).abs().max())
            # Independent linear projection identity in raw RGB coordinates.
            a = (self.v.conv1.weight.double() / self.std.double()).flatten(1)
            errors['null_convolution64'] = float(((patches[:1].double() - direct64) @ a.T).abs().max())
            # Unanchored reconstructed pixels accumulate FP32 convolution roundoff.
            # The actual dense controls already anchor all native49 tokens bitwise.
            assert errors['native_model'] < 3e-6
            assert errors['row_native_feature'] < 1e-4 and errors['row_native_cosine_error'] < 1e-8, errors
            assert errors['float_projection'] < 1e-5 and errors['null_convolution64'] < 1e-10
            singleton, _, _ = self(x[:1])
            reversed_rows, _, _ = self(x[:8].flip(0))
            for name in self.modes:
                errors[name + '_singleton'] = float((features[name][:1] - singleton[name]).abs().max())
                errors[name + '_order'] = float((features[name][:8] - reversed_rows[name].flip(0)).abs().max())
                assert errors[name + '_singleton'] < 5e-6 and errors[name + '_order'] < 5e-6
        assert all(torch.isfinite(v).all() for v in features.values()) and torch.isfinite(obs).all()
        return features, obs, errors
