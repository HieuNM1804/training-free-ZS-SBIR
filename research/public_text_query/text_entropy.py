"""Query-specific text temperature with fixed target semantic entropy."""
import math,torch
from torch.nn.functional import normalize
from text_common_geometry import TextCommonGeometry

class TextEntropy(TextCommonGeometry):
    def __init__(self,encoder,words,common_geometry='commongeometry_1x0',**options):
        super().__init__(encoder,words,**options)
        source,target=map(int,common_geometry.split('_')[1].split('x'))
        old=(self.source_axis,self.common_axis,self.basis,self.input_scale,self.lexical_source[self.subset])
        self.input_geometry=[old,self.recalibrated][source]
        self.output_geometry=[(self.lexical_target[self.subset],self.output_basis,self.output_scale),self.new_target][target]

    @torch.inference_mode()
    def variants(self,sketches):
        domain,common,basis,scale,atoms=self.input_geometry
        raw=normalize(sketches.double(),dim=-1)
        q=normalize(raw-(raw@domain)@domain.T,dim=-1)
        semantic=normalize(q-(q@common)@common.T,dim=-1)
        q=normalize((semantic@basis)*scale,dim=-1)
        scores,ids=(q@atoms.T).topk(128,dim=-1)
        target,basis,scale=self.output_geometry;result={}
        for effective in [2,4,8,16,32,64]:
            low=torch.zeros(len(q),1,device=q.device,dtype=q.dtype)
            high=torch.full_like(low,10000)
            for _ in range(48):
                temp=(low+high)/2
                logprob=(temp*scores).log_softmax(-1)
                entropy=-(logprob.exp()*logprob).sum(-1,keepdim=True)
                low=torch.where(entropy>math.log(effective),temp,low)
                high=torch.where(entropy>math.log(effective),high,temp)
            weights=(((low+high)/2)*scores).softmax(-1);rows=[]
            for lo in range(0,len(q),128):rows.append((weights[lo:lo+128,:,None]*target[ids[lo:lo+128]]).sum(1))
            text=torch.cat(rows);text=normalize(((text@basis)*scale)@basis.T,dim=-1)
            result[f'entropy_{effective}']=normalize(text+0.1*semantic,dim=-1).float()
        return result
