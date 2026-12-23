"""Public-text spectral normalization before a fixed continuous text query."""
import torch
from torch.nn.functional import normalize
from text_joint import TextJoint

class TextSpectral(TextJoint):
    def __init__(self,encoder,words,geometry='joint_32x1x1',**unused):
        super().__init__(encoder,words)
        rank,common,target_rank=map(int,geometry.split('_')[1].split('x'))
        self.source_axis,self.common_axis,dictionary=self.banks[(rank,common)]
        _,singular,vh=torch.linalg.svd(dictionary,full_matrices=False)
        self.basis=vh.T.contiguous()
        self.spectrum=singular.square()/len(words)
        self.dictionary_coordinates=dictionary@self.basis
        axes=self.target_axes[:,:target_rank]
        self.targets=normalize(self.target.double()-(self.target.double()@axes)@axes.T,dim=-1)

    @torch.inference_mode()
    def variants(self,sketches):
        axis=self.source_axis;common=self.common_axis
        q=normalize(sketches.double()-(sketches.double()@axis)@axis.T,dim=-1)
        q=normalize(q-(q@common)@common.T,dim=-1)@self.basis
        outputs={}
        for power in [0.0,0.25,0.5,1.0]:
            for floor in [0.01,0.1,1.0]:
                scale=(self.spectrum+floor*self.spectrum.max()).pow(-power/2)
                source=normalize(self.dictionary_coordinates*scale,dim=-1)
                query=normalize(q*scale,dim=-1)
                scores,ids=(query@source.T).topk(16,dim=-1)
                weights=(30*scores).softmax(-1)
                result=[]
                for first in range(0,len(query),128):
                    text=self.targets[ids[first:first+128]]
                    result.append(normalize((weights[first:first+128,:,None]*text).sum(1),dim=-1).float())
                outputs[f'spectral_{power}x{floor}']=torch.cat(result)
        return outputs
