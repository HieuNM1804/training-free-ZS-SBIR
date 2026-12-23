"""Per-query semantic agreement among fixed text hypotheses; no gallery input."""
import torch
from torch.nn.functional import normalize
from text_refined import TextRefined

class TextCoherent(TextRefined):
    @torch.inference_mode()
    def variants(self,sketches):
        raw=normalize(sketches.double(),dim=-1)
        q=normalize(raw-(raw@self.source_axis)@self.source_axis.T,dim=-1)
        semantic=normalize(q-(q@self.common_axis)@self.common_axis.T,dim=-1)
        q=normalize((semantic@self.basis)*self.input_scale,dim=-1)
        scores,ids=(q@self.atoms.T).topk(64,dim=-1)
        outputs={}
        for strength in [0,1,3,10]:
            for power in [1,2]:
                rows=[]
                for lo in range(0,len(q),128):
                    selected=ids[lo:lo+128];atoms=self.targets[selected]
                    affinity=(atoms@atoms.transpose(1,2)).clamp_min(0).pow(power)
                    affinity=affinity-torch.eye(64,dtype=q.dtype,device=q.device)[None]
                    logits=30*scores[lo:lo+128];probability=logits.softmax(-1)
                    for _ in range(8):
                        agreement=(affinity@probability[:,:,None]).squeeze(-1)
                        probability=(logits+strength*agreement).softmax(-1)
                    text=(probability[:,:,None]*atoms).sum(1)
                    text=normalize(((text@self.output_basis)*self.output_scale)@self.output_basis.T,dim=-1)
                    detail=semantic[lo:lo+128]
                    for kind,vector in [('raw',raw[lo:lo+128]),('semantic',detail),('residual',detail-(detail*text).sum(-1,keepdim=True)*text)]:
                        prefix='targetfusion_'+kind
                        if self.fusion.startswith(prefix):text=normalize(text+float(self.fusion[len(prefix):])*vector,dim=-1)
                    rows.append(text.float())
                outputs[f'coherent_{strength}x{power}']=torch.cat(rows)
        return outputs
