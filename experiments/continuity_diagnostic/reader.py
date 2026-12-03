"""Observe native attention; rotations are diagnostic counterfactuals only."""
import math
import torch
from torch.nn.functional import linear, normalize
from ports import select, rotate_target


HIGH = ((0, 8), (1, 3), (1, 5), (6, 11), (7, 10))
LOW = ((0, 3), (1, 0), (1, 9), (6, 8), (7, 7))


class Reader:
    def __init__(self, model):
        self.model = model
        self.handles = [b.register_forward_pre_hook(self.capture) for b in model.visual.transformer.resblocks]
        self.mean = torch.tensor([.48145466, .4578275, .40821073], device='cuda')[None, :, None, None]
        self.std = torch.tensor([.26862954, .26130258, .27577711], device='cuda')[None, :, None, None]

    def close(self):
        for h in self.handles: h.remove()

    def capture(self, block, args):
        x = block.ln_1(args[0]); length, batch, width = x.shape
        a = block.attn; heads = a.num_heads; dim = width // heads
        def shape(z): return z.permute(1, 0, 2).reshape(batch, length, heads, dim).permute(0, 2, 1, 3)
        q, k, v = map(shape, linear(x, a.in_proj_weight, a.in_proj_bias).chunk(3, -1))
        logits = q @ k.transpose(-1, -2) / math.sqrt(dim)
        logp = logits.log_softmax(-1)
        ids = self.selected[:, :3].clamp_min(0).to(x.device) + 1
        bi = torch.arange(batch, device=x.device)[:, None]; hi = torch.arange(heads, device=x.device)[None, :]
        observed = torch.stack([logp[bi, hi, ids[:, i:i+1], ids[:, 0:1]] for i in [1, 2]], -1)
        self.rows.append(observed)
        # Independent attention implementation validates indexing and softmax reconstruction.
        if self.verify:
            z = (logits.softmax(-1) @ v).permute(2, 0, 1, 3).reshape(length, batch, width)
            z = linear(z, a.out_proj.weight, a.out_proj.bias)
            native = block.attention(x)
            error = float((z-native).abs().max())
            self.attention_error = max(self.attention_error, error)
            assert error < 2e-5, error

    @torch.inference_mode()
    def __call__(self, pixels, verify=False):
        raw_float = (pixels*self.std+self.mean)*255
        raw = raw_float.round().to(torch.uint8).cpu()
        assert float((raw_float-raw_float.round()).abs().max()) < 2e-4
        self.selected = select(raw)
        self.verify = verify; self.attention_error = 0.
        features = {}; observations = []
        for name, turns in [('native', 0), ('rotate90', 1), ('rotate270', 3)]:
            changed = pixels if turns == 0 else rotate_target(pixels, self.selected, turns)
            self.rows = []
            features[name] = normalize(self.model.encode_image(changed).float(), dim=-1)
            assert len(self.rows) == 12
            observations.append(torch.stack(self.rows, 1))
            if verify:
                reverse = changed if turns == 0 else rotate_target(changed, self.selected, 4-turns)
                assert torch.equal(reverse, pixels)
        return features, torch.stack(observations, 1), self.selected, self.attention_error
