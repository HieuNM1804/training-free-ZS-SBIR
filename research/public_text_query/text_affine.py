"""Local affine reconstruction over frozen text atoms, independently per query."""
import torch
from torch.nn.functional import normalize
from text_entropy import TextEntropy

class TextAffine(TextEntropy):
    @torch.inference_mode()
    def variants(self,sketches):
        domain,common,basis,scale,atoms=self.input_geometry
        raw=normalize(sketches.double(),dim=-1)
        q=normalize(raw-(raw@domain)@domain.T,dim=-1)
        semantic=normalize(q-(q@common)@common.T,dim=-1)
        q=normalize((semantic@basis)*scale,dim=-1)
        logits=q@atoms.T;target,basis,scale=self.output_geometry;result={}
        for count in [8,32,128]:
            ids=logits.topk(count,dim=-1).indices
            for ridge in [0.01,0.1,1.0]:
                rows=[]
                for lo in range(0,len(q),64):
                    selected=ids[lo:lo+64]
                    delta=atoms[selected]-q[lo:lo+64,None,:]
                    gram=delta@delta.transpose(1,2)
                    trace=gram.diagonal(dim1=-2,dim2=-1).mean(-1)
                    system=gram+ridge*trace[:,None,None]*torch.eye(count,device=q.device,dtype=q.dtype)
                    ones=torch.ones(len(delta),count,1,dtype=q.dtype)
                    unscaled=torch.linalg.solve(system.cpu(),ones).to(q.device)
                    denominator=unscaled.sum(1,keepdim=True)
                    assert (denominator.abs()>1e-10).all()
                    weights=(unscaled/denominator).squeeze(-1)
                    assert (weights.sum(-1)-1).abs().max()<1e-8
                    text=(weights[:,:,None]*target[selected]).sum(1)
                    text=normalize(((text@basis)*scale)@basis.T,dim=-1)
                    rows.append(normalize(text+0.1*semantic[lo:lo+64],dim=-1).float())
                result[f'affine_{count}x{ridge}']=torch.cat(rows)
        return result
