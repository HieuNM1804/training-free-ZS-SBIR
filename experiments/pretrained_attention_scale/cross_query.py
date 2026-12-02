"""Fixed CALIP-style cross attention for public-text concept selection."""
import torch
from torch.nn.functional import normalize
from query import Baseline

class CrossModalQuery(Baseline):
    def __init__(self,constants,attention_scale):
        super().__init__(constants)
        assert 0<attention_scale<1000
        self.attention_scale=float(attention_scale)

    def geometry(self,value):
        value=normalize(value.double(),dim=-1)
        value=normalize(value-(value@self.domain)@self.domain.T,dim=-1)
        value=normalize(value-(value@self.common)@self.common.T,dim=-1)
        return normalize((value@self.input_basis)*self.input_scale,dim=-1)

    @torch.inference_mode()
    def encode(self,global_features,patch_features):
        assert patch_features.shape==(len(global_features),49,512)
        outputs=[];statistics=[]
        for start in range(0,len(global_features),64):
            q=self.geometry(global_features[start:start+64])
            patches=self.geometry(patch_features[start:start+64])
            affinity=self.attention_scale*(patches@self.atoms.T)
            text_attention=affinity.softmax(dim=1)
            visual_attention=affinity.softmax(dim=2)
            adapted_text=text_attention.transpose(1,2)@patches
            adapted_visual=visual_attention@self.atoms
            pooled=adapted_visual.mean(1)+adapted_visual.max(1).values
            original=q@self.atoms.T
            text_score=(adapted_text*q[:,None,:]).sum(-1)
            visual_score=pooled@self.atoms.T
            scores=original+text_score+visual_score
            ids=scores.topk(8,dim=-1).indices
            text=self.target[ids].sum(1)
            transported=(q@self.rotation_left)@self.rotation_right
            text=0.9*text+0.1*transported
            text=normalize(((text@self.output_basis)*self.output_scale)@self.output_basis.T,dim=-1)
            outputs.append(normalize(text,dim=-1).float())
            before=original.topk(8,dim=-1).indices
            overlap=(ids[:,:,None]==before[:,None,:]).any(-1).float().mean(-1)
            statistics.append(torch.stack([overlap,original.std(-1),text_score.std(-1),visual_score.std(-1)],-1))
        return torch.cat(outputs),torch.cat(statistics)
