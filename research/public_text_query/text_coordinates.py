"""Local text reconstruction, solved independently per sketch without gradients."""
import torch
from torch.nn.functional import normalize
from text_entropy import TextEntropy

class TextCoordinates(TextEntropy):
    @torch.inference_mode()
    def variants(self,sketches):
        domain,common,basis,scale,atoms=self.input_geometry
        raw=normalize(sketches.double(),dim=-1)
        q=normalize(raw-(raw@domain)@domain.T,dim=-1)
        semantic=normalize(q-(q@common)@common.T,dim=-1)
        q=normalize((semantic@basis)*scale,dim=-1)
        logits=q@atoms.T;target,basis,scale=self.output_geometry;result={}
        for count in [8,32,128]:
            values,ids=logits.topk(count,dim=-1)
            for ridge in [0.01,0.1,1.0,10.0]:
                rows=[]
                for lo in range(0,len(q),64):
                    selected=ids[lo:lo+64];neighbors=atoms[selected]
                    gram=neighbors@neighbors.transpose(1,2)
                    system=gram+ridge*torch.eye(count,device=q.device,dtype=q.dtype)
                    rhs=values[lo:lo+64]
                    weights=torch.linalg.solve(system.cpu(),rhs.cpu().unsqueeze(-1)).squeeze(-1).to(q.device)
                    error=(system@weights.unsqueeze(-1)).squeeze(-1)-rhs
                    assert error.abs().max()<1e-7
                    text=(weights[:,:,None]*target[selected]).sum(1)
                    text=normalize(((text@basis)*scale)@basis.T,dim=-1)
                    rows.append(normalize(text+0.1*semantic[lo:lo+64],dim=-1).float())
                result[f'coordinates_{count}x{ridge}']=torch.cat(rows)
        return result
