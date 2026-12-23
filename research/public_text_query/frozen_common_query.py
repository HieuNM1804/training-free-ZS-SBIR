"""Independent sketch-to-text query using a fixed public lexical extension."""
import torch
from torch.nn.functional import normalize
from frozen_text_query import FrozenTextQuery

class FrozenCommonQuery(FrozenTextQuery):
    @torch.inference_mode()
    def __init__(self,source,target,lexical_source,lexical_target,concepts=64,temperature=30):
        super().__init__(source,target)
        original_target=target.double()
        assert lexical_source.shape==lexical_target.shape
        assert lexical_source.ndim==2 and lexical_source.shape[1]==512
        assert 1<=concepts<=len(lexical_source) and temperature>0
        self.concepts=concepts;self.temperature=temperature
        source=lexical_source.double();target=lexical_target.double()
        source=normalize(source-(source@self.domain)@self.domain.T,dim=-1)
        source=normalize(source-(source@self.common)@self.common.T,dim=-1)
        self.source=normalize((source@self.source_basis)*self.source_scale,dim=-1)
        # Removal axes come from the original public photo-text bank.
        _,_,vh=torch.linalg.svd(original_target,full_matrices=False)
        axes=vh[:2].T.contiguous()
        self.target=normalize(target-(target@axes)@axes.T,dim=-1)

    @torch.inference_mode()
    def __call__(self,sketches):
        assert sketches.ndim==2 and sketches.shape[1]==512
        outputs=[]
        for batch in sketches.split(128):
            q=normalize(batch.double(),dim=-1)
            q=normalize(q-(q@self.domain)@self.domain.T,dim=-1)
            semantic=normalize(q-(q@self.common)@self.common.T,dim=-1)
            q=normalize((semantic@self.source_basis)*self.source_scale,dim=-1)
            values,ids=(q@self.source.T).topk(self.concepts,dim=-1)
            weights=(self.temperature*values).softmax(-1)
            text=(weights[:,:,None]*self.target[ids]).sum(1)
            text=normalize(((text@self.target_basis)*self.target_scale)@self.target_basis.T,dim=-1)
            outputs.append(normalize(text+0.1*semantic,dim=-1).float())
        return torch.cat(outputs)
