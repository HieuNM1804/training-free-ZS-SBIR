"""Public-text density correction for a continuous sketch-to-text query."""
import math,torch
from torch.nn.functional import normalize
from text_posterior import TextPosterior

class TextDensity(TextPosterior):
    def __init__(self,encoder,words,source_rank=32,target_rank=1,posterior_key='posterior_16x30'):
        super().__init__(encoder,words,source_rank,target_rank)
        self.posterior_key=posterior_key
        self.count,self.temperature=map(int,posterior_key.split('_')[1].split('x'))
        self.penalties={}
        for name,bank in [('source',self.dictionary),('target',self.targets)]:
            value=torch.logsumexp(self.temperature*(bank@bank.T),dim=0)-math.log(len(bank))
            self.penalties[name]=value-value.mean()

    @torch.inference_mode()
    def variants(self,sketches):
        q=self.prepare_query(sketches)
        base=self.temperature*(q@self.dictionary.T)
        outputs={'density_plain':self.encode_choice(sketches,self.posterior_key)}
        for name,penalty in self.penalties.items():
            for strength in [0.5,1.0,2.0]:
                logits=base-strength*penalty[None]
                scores,ids=logits.topk(self.count,dim=-1)
                weights=scores.softmax(-1)
                result=torch.empty_like(q)
                for start in range(0,len(q),128):
                    result[start:start+128]=(weights[start:start+128,:,None]*self.targets[ids[start:start+128]]).sum(1)
                outputs[f'density_{name}{strength}']=normalize(result,dim=-1).float()
        return outputs
