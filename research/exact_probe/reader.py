"""Same counterfactual reader, with an exact affine readout preimage."""
import torch
from torch.nn.functional import normalize
from legacy_reader import Reader as SharedReader
from geometry import Preimage

class Reader(SharedReader):
    def __init__(self,visual,bank):
        self.v=visual;self.b=visual.transformer.resblocks[-1];self.bank=bank
        self.geometry=Preimage(visual,bank)
        self.perm=torch.randperm(len(bank),generator=torch.Generator().manual_seed(42)).cuda()
        self.min_cosine=1.;self.max_mean_error=0.;self.max_std_error=0.

    def donors(self,cls):
        donor,meta=self.geometry.donors(cls)
        projected=normalize(self.v.ln_post(donor)@self.v.proj,dim=-1)
        cosine=(projected*self.bank[None]).sum(-1)
        me=(donor.mean(-1)-cls.mean(-1)[:,None]).abs().max()
        se=(donor.std(-1,unbiased=False)-cls.std(-1,unbiased=False)[:,None]).abs().max()
        self.min_cosine=min(self.min_cosine,float(cosine.min()))
        self.max_mean_error=max(self.max_mean_error,float(me))
        self.max_std_error=max(self.max_std_error,float(se))
        assert cosine.min()>.99999 and me<1e-5 and se<1e-5,(cosine.min(),me,se)
        return donor
