"""Explicit forward-only attention dropout; all model modules stay in eval."""
import torch
from torch.nn.functional import linear


class RoutingDropout:
    def __init__(self, model, probability=.2):
        self.p = probability
        self.draw = None
        self.ids = []
        self.view = 0
        self.handles = []
        self.direct_error = None
        for j, block in enumerate(model.visual.transformer.resblocks):
            self.handles.append(block.attn.register_forward_hook(self.hook(j)))

    def set(self, draw=None, ids=(), view=0):
        self.draw, self.ids, self.view = draw, list(ids), view

    def mask(self, j, shape, device):
        rows = []
        for query in self.ids:
            seed = 42 + int(query)*1000003 + self.draw*10007 + self.view*101 + j
            gen = torch.Generator(device=device).manual_seed(seed)
            rows.append(torch.rand(shape, device=device, generator=gen) >= self.p)
        return torch.stack(rows)

    def hook(self, j):
        def run(module, args, output):
            if self.draw is None or self.p == 0:
                return output
            x = args[0]
            length, batch, width = x.shape
            assert batch == len(self.ids)
            heads, dim = module.num_heads, width // module.num_heads
            def reshape(z):
                return z.permute(1, 0, 2).reshape(batch, length, heads, dim).permute(0, 2, 1, 3)
            q, k, v = map(reshape, linear(x, module.in_proj_weight, module.in_proj_bias).chunk(3, -1))
            a = (q @ k.transpose(-1, -2) / dim**.5).softmax(-1)
            keep = self.mask(j, (heads, length, length), x.device).to(a.dtype) / (1-self.p)
            delta = ((a * (keep-1)) @ v).permute(2, 0, 1, 3).reshape(length, batch, width)
            changed = output[0] + linear(delta, module.out_proj.weight, None)
            if self.direct_error is None:
                expected = ((a*keep) @ v).permute(2, 0, 1, 3).reshape(length, batch, width)
                expected = linear(expected, module.out_proj.weight, module.out_proj.bias)
                self.direct_error = (changed-expected).abs().max().item()
                assert self.direct_error < 1e-4, self.direct_error
            return changed, output[1]
        return run

    def close(self):
        for handle in self.handles:
            handle.remove()
