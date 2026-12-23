"""Orthogonal text decomposition with direct per-query linear solves only."""
import torch
from torch.nn.functional import normalize
from text_centered_pursuit import TextCenteredPursuit

class TextOrthogonal(TextCenteredPursuit):
    @torch.inference_mode()
    def variants(self,sketches):
        outputs={k:[] for k in self.steps}
        for block in sketches.split(128):
            query=self.prepare_query(block)
            residual=query.clone()
            mask=torch.zeros(len(query),len(self.source),device=query.device,dtype=torch.bool)
            indices=[]
            for step in range(1,max(self.steps)+1):
                correlations=(residual@self.dictionary.T).masked_fill(mask,-torch.inf)
                ids=correlations.argmax(-1)
                mask.scatter_(1,ids[:,None],True);indices.append(ids)
                selected=torch.stack(indices,dim=1)
                atoms=self.dictionary[selected]
                gram=atoms@atoms.transpose(1,2)
                rhs=(atoms@query.unsqueeze(-1)).squeeze(-1)
                regularized=gram+1e-6*torch.eye(step,device=query.device,dtype=query.dtype)
                weights=torch.linalg.solve(regularized.cpu(),rhs.cpu().unsqueeze(-1)).squeeze(-1).to(query.device)
                assert torch.isfinite(weights).all()
                error=(regularized@weights.unsqueeze(-1)).squeeze(-1)-rhs
                assert error.abs().max()<1e-8
                weights=weights.clamp_min(0)
                residual=query-(weights.unsqueeze(-1)*atoms).sum(1)
                if step in self.steps:
                    text=(weights.unsqueeze(-1)*self.targets[selected]).sum(1)
                    outputs[step].append(normalize(text,dim=-1).float())
        return {'orthogonal_'+str(k):torch.cat(parts) for k,parts in outputs.items()}
