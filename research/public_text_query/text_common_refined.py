"""Seen-only posterior refinement over public-frequency vocabulary."""
import torch
from torch.nn.functional import normalize
from text_common import TextCommon

class TextCommonRefined(TextCommon):
    def __init__(self,encoder,words,minimum=30,**options):
        super().__init__(encoder,words,**options)
        self.subset=self.subsets[minimum]
        self.lexicon_size=len(self.subset)

    @torch.inference_mode()
    def variants(self,sketches):
        q=normalize(sketches.double(),dim=-1)
        q=normalize(q-(q@self.source_axis)@self.source_axis.T,dim=-1)
        semantic=normalize(q-(q@self.common_axis)@self.common_axis.T,dim=-1)
        q=normalize((semantic@self.basis)*self.input_scale,dim=-1)
        logits=q@self.lexical_source[self.subset].T;result={}
        for count in [8,16,32,64,128]:
            scores,positions=logits.topk(count,dim=-1);ids=self.subset[positions]
            for temperature in [10,30,60,100]:
                weights=(temperature*scores).softmax(-1);rows=[]
                for lo in range(0,len(q),128):
                    rows.append((weights[lo:lo+128,:,None]*self.lexical_target[ids[lo:lo+128]]).sum(1))
                text=torch.cat(rows)
                text=normalize(((text@self.output_basis)*self.output_scale)@self.output_basis.T,dim=-1)
                result[f'commonrefined_{count}x{temperature}']=normalize(text+0.1*semantic,dim=-1).float()
        return result
