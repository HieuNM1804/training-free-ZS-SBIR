import numpy as np
import torch
from torch.nn.functional import normalize

from geometry import build_geometry, literal_families, score_nouns


def test_longest_head_requires_a_whole_suffix():
    names=["car","sports car","dog","electric sports car","boxcar","guard dog","dog sled"]
    assert literal_families(names,3)==[[],[3],[5]]


def test_explicit_quotient_and_rotation():
    words=["car","dog","bell","fast car","old car","red car","little dog","blue dog","brass bell","metal bell"]
    a=normalize(torch.randn(len(words),19,generator=torch.Generator().manual_seed(7),dtype=torch.float64))
    b,groups=build_geometry(a.numpy(),words,3)
    torch.testing.assert_close(b["rank"],torch.tensor([2,1,1]))
    u=normalize(torch.randn(8,19,generator=torch.Generator().manual_seed(8),dtype=torch.float64))
    out=score_nouns(u,a[:3],b)
    for c in range(3):
        d=a[groups[c][1:]]-a[groups[c][0]]
        diff=d-(d@a[c])[:,None]*a[c]
        quotient=normalize(u-(u@diff.T)@torch.linalg.pinv(diff@diff.T)@diff)
        uncorrected=quotient@a[c]
        torch.testing.assert_close(uncorrected,out["uncorrected"][:,c])
        factor=(1-(1-(u@a[c]).square())*int(b["rank"][c])/18).sqrt()
        torch.testing.assert_close(factor*uncorrected,out["modifier"][:,c])
        for key in ("rotated","foreign"):
            v=b[key][b["owner"]==c]
            np.testing.assert_allclose((v@a[c]).numpy(),0,atol=1e-10)
