"""Public text-only orthogonal transport of an independent sketch query."""
import torch
from torch.nn.functional import normalize
from text_entropy import TextEntropy

class TextRotationQuery(TextEntropy):
    @torch.inference_mode()
    def __init__(self,encoder,words,**options):
        super().__init__(encoder,words,**options)
        atoms=self.input_geometry[-1];target=self.output_geometry[0]
        self.left,self.values,self.right=torch.linalg.svd(atoms.T@target,full_matrices=False)
        rotation=self.left@self.right
        assert torch.allclose(rotation.T@rotation,torch.eye(512,device=rotation.device,dtype=rotation.dtype),atol=1e-8,rtol=1e-8)

    @torch.inference_mode()
    def variants(self,sketches):
        domain,common,basis,scale,atoms=self.input_geometry
        raw=normalize(sketches.double(),dim=-1)
        q=normalize(raw-(raw@domain)@domain.T,dim=-1)
        semantic=normalize(q-(q@common)@common.T,dim=-1)
        q=normalize((semantic@basis)*scale,dim=-1)
        target,basis,scale=self.output_geometry
        scores,ids=(q@atoms.T).topk(32,dim=-1)
        weights=(30*scores).softmax(-1);rows=[]
        for lo in range(0,len(q),128):rows.append((weights[lo:lo+128,:,None]*target[ids[lo:lo+128]]).sum(1))
        posterior=torch.cat(rows);result={}
        for rank in [64,128,256,512]:
            mapped=(q@self.left[:,:rank])@self.right[:rank]
            for blend in [0.0,0.1,0.5,1.0]:
                text=(1-blend)*posterior+blend*mapped
                text=normalize(((text@basis)*scale)@basis.T,dim=-1)
                result[f'rotationquery_{rank}x{blend}']=normalize(text+0.1*semantic,dim=-1).float()
        return result
