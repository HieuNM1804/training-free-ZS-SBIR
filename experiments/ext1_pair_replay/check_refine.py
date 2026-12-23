"""CPU algebra and prompt-table tests. No images."""
import json
from pathlib import Path
import numpy as np
import torch
from .refine_descriptor import ReferenceMeasure, normalized_evidence, support, PUBLIC

def check():
    torch.set_num_threads(1)
    torch.manual_seed(42)
    prompts, native, extra = support()
    assert prompts == json.loads(PUBLIC.read_bytes())['ids']
    assert len(prompts) == 2 and len(prompts[0]) == 601 and len(native) == 32875
    assert int(extra.sum()) == 32520
    raw = torch.randn(8, 3, dtype=torch.float64)
    m = torch.tensor([.25, .25, .5], dtype=torch.float64)
    z = normalized_evidence(raw, m)
    l = raw.exp()
    total = l @ m
    expected = (l * m) @ l.T / (total[:, None] * total[None])
    torch.testing.assert_close(z @ z.T / m.min(), expected, atol=1.e-12, rtol=0)
    split = torch.tensor([.25, .05, .075, .125, .5], dtype=m.dtype)
    zz = normalized_evidence(raw[:, [0, 1, 1, 1, 2]], split)
    torch.testing.assert_close(zz @ zz.T / split.min(), expected, atol=1.e-12, rtol=0)
    class TestEncoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_parameter("dummy", torch.nn.Parameter(torch.zeros(1), requires_grad=False))
            self.calls = []
        def encode_text(self, t):
            self.calls.append(t)
            # Encode one simple lookup on two token IDs, solely to check row order and alignment.
            return torch.nn.functional.one_hot((t[:, 5]+t[:, 2]) % 512, 512).float()

    fake = TestEncoder().eval()
    api = ReferenceMeasure.from_clip_text(fake)
    ids = torch.cat(fake.calls)
    for k, rows in enumerate(prompts):
        for j, row in enumerate(rows):
            t = ids[k*601+j]
            assert t[:len(row)].tolist()==row and t[len(row):].count_nonzero()==0
        idx = ids[1202:].view(2,len(native),77)[k]
        assert (idx[:,:5]==torch.tensor(rows[0][:5])).all()
        assert (idx[:,5]==native).all() and (idx[:,6]==269).all() and (idx[:,7]==49407).all()
        assert idx[:,8:].count_nonzero()==0
    assert len(api.mass)==33121
    for mass in (api.mass[:601],api.mass[601:]):
        torch.testing.assert_close(mass.sum(),torch.tensor(.5),rtol=0,atol=2e-7)
    unit = torch.nn.functional.normalize(torch.randn(3,512))
    for role in ('sketch','photo'):
        mat=api.descriptor(unit,role)
        torch.testing.assert_close(mat[0],api.descriptor(unit[0],role),rtol=2.e-5,atol=1.e-7)
        assert not mat.requires_grad
    print("reference mass, refinement identity, 66952 prompts and single-image API OK")
if __name__ == '__main__':check()
