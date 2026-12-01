"""Independent selection of one source template for each sketch, without averaging."""
import torch
from selected_text import TEMPLATES
from calibration import transport_bias
from hypotheses import maximum_text_evidence

class AdaptiveSourceRetrieval:
    @torch.inference_mode()
    def __init__(self,base,gallery,encoder,config,chosen_names):
        self.index=base.index
        self.banks=[self.index.source]
        self.biases=[self.index.query_bias]
        self.templates=['frozen_best']
        for template in TEMPLATES:
            if template==config.source_prompt:continue
            bank=encoder.encode([template.format(w) for w in chosen_names])
            bias=self.index.query_bias
            if config.correction_domain=='source':
                evidence=gallery@bank.T
                if config.correction_kind=='median':
                    center=evidence.median(0).values;bias=-(center-center.mean())
                else:bias,_=transport_bias(evidence,config.correction_temperature)
                bias=config.correction_strength*bias
            self.banks.append(bank);self.biases.append(bias);self.templates.append(template)
        self.bank=torch.cat(self.banks,0);self.bias=torch.stack(self.biases)
        self.metadata={'templates':self.templates,'chosen_names':chosen_names,'query_independent':True}
        self.mode='identity'

    @torch.inference_mode()
    def project(self,query):
        chunks=[]
        for part in query.split(128):
            padded=torch.zeros((128,part.shape[1]),device=part.device,dtype=torch.float64)
            padded[:len(part)]=part.double()
            raw=(padded@self.bank.double().T)[:len(part)].float()
            chunks.append(raw.reshape(len(part),len(self.banks),-1)+self.bias)
        scores=torch.cat(chunks)
        if self.mode=='identity':return scores[:,0]
        p=(100*scores).softmax(-1)
        if self.mode=='entropy':quality=(p*p.clamp_min(1e-30).log()).sum(-1)
        elif self.mode=='confidence':quality=p.amax(-1)
        elif self.mode=='margin':
            top=scores.topk(2,dim=-1).values;quality=top[:,:,0]-top[:,:,1]
        else:raise ValueError(self.mode)
        selected=quality.argmax(1)
        return scores[torch.arange(len(query),device=query.device),selected]

    @torch.inference_mode()
    def score(self,query):
        return maximum_text_evidence(self.project(query),self.index.photo_evidence,self.index.hypotheses,self.index.query_prior)
