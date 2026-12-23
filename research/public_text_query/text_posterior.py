"""A soft concept posterior produces one continuous text-space query."""
import torch
from torch.nn.functional import normalize
from text_centered_pursuit import TextCenteredPursuit

class TextPosterior(TextCenteredPursuit):
    @torch.inference_mode()
    def encode_choice(self,sketches,name):
        count,temperature=map(int,name.split('_')[1].split('x'))
        assert count in [4,16,64,601] and temperature in [10,30,100]
        query=self.prepare_query(sketches)
        scores,indices=(query@self.dictionary.T).topk(count,dim=-1)
        weights=(temperature*scores).softmax(-1)
        output=torch.empty_like(query)
        for first in range(0,len(query),128):
            output[first:first+128]=(weights[first:first+128,:,None]*self.targets[indices[first:first+128]]).sum(1)
        return normalize(output,dim=-1).float()

    @torch.inference_mode()
    def variants(self,sketches):
        query=self.prepare_query(sketches)
        logits=query@self.dictionary.T
        result={}
        for count in [4,16,64,601]:
            scores,indices=logits.topk(count,dim=-1)
            for temperature in [10,30,100]:
                weights=(temperature*scores).softmax(-1)
                output=torch.empty_like(query)
                for first in range(0,len(query),128):
                    ids=indices[first:first+128]
                    output[first:first+128]=(weights[first:first+128,:,None]*self.targets[ids]).sum(1)
                result[f'posterior_{count}x{temperature}']=normalize(output,dim=-1).float()
        return result
