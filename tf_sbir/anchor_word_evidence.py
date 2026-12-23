"""Infer one B1 text query by testing each word's predictions on fixed seen photographs."""

import torch
from torch.nn import functional as F


def source_logits(model,u):
    q=F.normalize(u.double(),dim=-1)
    q=F.normalize(q-(q@model.domain)@model.domain.T,dim=1)
    q=F.normalize(q-(q@model.common)@model.common.T,dim=1)
    q=F.normalize((q@model.input_basis)*model.input_scale,dim=1)
    return q@model.atoms.T


class WordEvidence:
    def __init__(self,model,native,patch):
        self.model=model
        self.n=len(native)
        work=patch.double().cpu()
        mu=work.mean(0)
        cov=(work-mu).T@(work-mu)/len(work)
        e,u=torch.linalg.eigh(cov)
        self.white=((u*(e.clamp_min(0)+e.mean()).rsqrt())@u.T).to(patch)
        self.mu=mu.to(patch)
        self.v=self.visual(patch)
        # A single B1 word is itself an exact k=1 retrieval query.
        a=F.normalize(model.output_atoms,dim=1).float()
        self.log_given_word=(30*(native@a.T)).log_softmax(0)
        self.given_word=self.log_given_word.exp()
        assert (self.given_word.sum(0)-1).abs().max()<2e-5
        flat=torch.full((1,self.n),1/self.n,device=patch.device)
        self.null_error=float((self.n*(flat@self.given_word)-1).abs().max())
        assert self.null_error<3e-5

    def visual(self,x):
        return F.normalize((x-self.mu)@self.white,dim=1)

    def text_query(self,prior,evidence,k,restrict):
        logits=prior+evidence.double()
        idx=(prior if restrict else logits).topk(k,dim=1).indices
        weights=logits.gather(1,idx).softmax(1)
        raw=(weights[:,:,None]*self.model.target[idx]).sum(1)
        return F.normalize(self.model.to_output(raw),dim=1).float()

    def read(self,features,k,beta):
        prior=beta*source_logits(self.model,features["native"])
        p=self.visual(features["patch"])
        w=(30*(p@self.v.T)).softmax(1)
        bayes=(self.n*(w@self.given_word)).clamp_min(1e-30).log()
        wrong=(self.n*(w@self.given_word.roll(971,0))).clamp_min(1e-30).log()
        # Expected log likelihood, centered by the uniform-anchor expectation.
        log_ratio=(w-1/self.n)@self.log_given_word
        zero=torch.zeros_like(bayes)
        return {"original":self.text_query(prior,zero,k,True),"restricted":self.text_query(prior,bayes,k,True),
            "renewed":self.text_query(prior,bayes,k,False),"log_mass":self.text_query(prior,log_ratio,k,False),
            "wrong":self.text_query(prior,wrong,k,False),"image_word":self.text_query(prior*0,bayes,k,False),
            "visual":p,"changed":prior.argmax(1)!=(prior+bayes).argmax(1)}
