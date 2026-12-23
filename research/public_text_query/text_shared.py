"""Shared text directions reweight independent sketch-to-concept inference."""
import torch
from torch.nn.functional import normalize
from text_entropy import TextEntropy

class TextShared(TextEntropy):
    @torch.inference_mode()
    def __init__(self,encoder,words,**options):
        super().__init__(encoder,words,**options)
        atoms=self.input_geometry[-1];target=self.output_geometry[0]
        self.left,self.singular,_=torch.linalg.svd(atoms.T@target,full_matrices=False)
        self.source_coordinates=atoms@self.left

    @torch.inference_mode()
    def variants(self,sketches):
        domain,common,basis,scale,_=self.input_geometry
        raw=normalize(sketches.double(),dim=-1)
        q=normalize(raw-(raw@domain)@domain.T,dim=-1)
        semantic=normalize(q-(q@common)@common.T,dim=-1)
        q=normalize((semantic@basis)*scale,dim=-1)@self.left
        target,basis,scale=self.output_geometry;result={}
        for rank in [64,128,256,512]:
            for power in [0.0,0.25,0.5,1.0]:
                weights=self.singular[:rank].clamp_min(1e-10).pow(power)
                source=normalize(self.source_coordinates[:,:rank]*weights,dim=-1)
                query=normalize(q[:,:rank]*weights,dim=-1)
                values,ids=(query@source.T).topk(32,dim=-1)
                posterior=(30*values).softmax(-1);rows=[]
                for lo in range(0,len(q),128):rows.append((posterior[lo:lo+128,:,None]*target[ids[lo:lo+128]]).sum(1))
                text=torch.cat(rows);text=normalize(((text@basis)*scale)@basis.T,dim=-1)
                result[f'shared_{rank}x{power}']=normalize(text+0.1*semantic,dim=-1).float()
        return result
