"""Sparse text decoding after eliminating public depiction directions."""
import torch
from torch.nn.functional import normalize
from sparse_text_index import SparseTextRetrieval

@torch.inference_mode()
def public_depiction_basis(drawing_bank,photo_bank):
    difference=drawing_bank.double()-photo_bank.double()
    values,vectors=torch.linalg.eigh(difference.T@difference)
    order=values.argsort(descending=True)
    return vectors[:,order],values[order]

class NuisanceSparseRetrieval(SparseTextRetrieval):
    @torch.inference_mode()
    def __init__(self,method,gallery,basis,rank,penalty=.225,penalty_fraction=None):
        super().__init__(method,gallery,penalty,'raw',calibrate=True)
        self.basis=basis[:,:rank]
        self.penalty_fraction=penalty_fraction
        assert penalty_fraction is None or 0<=penalty_fraction<1
        dictionary=self.dictionary
        if rank:dictionary=dictionary-(dictionary@self.basis)@self.basis.T
        self.dictionary=dictionary
        identity=torch.eye(len(dictionary),device=dictionary.device,dtype=dictionary.dtype)
        self.inverse=torch.linalg.inv(self.dictionary@self.dictionary.T+identity)
        self.metadata.update(depiction_rank=rank,public_only_basis=True,penalty_fraction=penalty_fraction)

    @torch.inference_mode()
    def coefficients(self,query):
        result=[];primal=[];dual_residual=[];kkt=[]
        for part in query.split(128):
            block=torch.zeros((128,part.shape[1]),device=part.device,dtype=torch.float64)
            block[:len(part)]=normalize(part.double(),dim=1)
            if self.basis.shape[1]:block=block-(block@self.basis)@self.basis.T
            rhs=block@self.dictionary.T+self.correction
            penalty=self.penalty if self.penalty_fraction is None else self.penalty_fraction*rhs.amax(1,keepdim=True).clamp_min(0)
            z=torch.zeros_like(rhs);u=torch.zeros_like(rhs)
            for _ in range(self.steps):
                x=(rhs+z-u)@self.inverse;old=z;z=(x+u-penalty).clamp_min(0);u=u+x-z
            grad=z@(self.dictionary@self.dictionary.T)-rhs+penalty
            residual=torch.where(z>1e-6,grad.abs(),(-grad).clamp_min(0))
            result.append(z[:len(part)])
            primal.append((x-z)[:len(part)].abs().amax())
            dual_residual.append((z-old)[:len(part)].abs().amax())
            kkt.append(residual[:len(part)].amax())
        z=torch.cat(result)
        self.last_checks={'primal_max':float(torch.stack(primal).amax()),'dual_max':float(torch.stack(dual_residual).amax()),'kkt_max':float(torch.stack(kkt).amax()),'empty_queries':int((z.sum(1)==0).sum()),'mean_active_atoms':float((z>1e-6).double().sum(1).mean())}
        return z

    @torch.inference_mode()
    def score_cached(self,query,query_evidence):
        assert len(query)==len(query_evidence)
        original=self.core.index.project
        try:
            self.core.index.project=lambda _:query_evidence
            return self.core.score(query)
        finally:self.core.index.project=original
