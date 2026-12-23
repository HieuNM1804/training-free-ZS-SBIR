"""Public text mean correction for independent sketch-to-text reconstruction."""
import torch
from torch.nn.functional import normalize
from text_entropy import TextEntropy

class TextCentering(TextEntropy):
    @torch.inference_mode()
    def __init__(self,encoder,words,**options):
        super().__init__(encoder,words,**options)
        from text_common import P
        bank=torch.load(P/'public-lexicon.pt',weights_only=True)
        source=bank['source'][self.subset.cpu()].cuda().double()
        self.domain=self.input_geometry[0]
        self.uncentered=normalize(source-(source@self.domain)@self.domain.T,dim=-1)
        self.mean=self.uncentered.mean(0,keepdim=True)
        self.banks={}
        for weight in [0.0,0.5,1.0]:
            centered=normalize(self.uncentered-weight*self.mean,dim=-1)
            _,s,vh=torch.linalg.svd(centered,full_matrices=False)
            basis=vh.T.contiguous();s=s.square()/len(centered)
            scale=(s+0.1*s.max()).pow(-0.125)
            self.banks[weight]=(basis,scale,normalize((centered@basis)*scale,dim=-1))

    @torch.inference_mode()
    def variants(self,sketches):
        raw=normalize(sketches.double(),dim=-1)
        q=normalize(raw-(raw@self.domain)@self.domain.T,dim=-1)
        common=self.input_geometry[1]
        semantic=normalize(q-(q@common)@common.T,dim=-1)
        target,basis,scale=self.output_geometry;result={}
        for text_weight,(input_basis,input_scale,atoms) in self.banks.items():
            for query_weight in [0.0,0.5,1.0,1.5,2.0]:
                query=normalize(q-query_weight*self.mean,dim=-1)
                query=normalize((query@input_basis)*input_scale,dim=-1)
                scores,ids=(query@atoms.T).topk(32,dim=-1)
                weights=(30*scores).softmax(-1);rows=[]
                for lo in range(0,len(q),128):rows.append((weights[lo:lo+128,:,None]*target[ids[lo:lo+128]]).sum(1))
                text=torch.cat(rows);text=normalize(((text@basis)*scale)@basis.T,dim=-1)
                result[f'centering_{text_weight}x{query_weight}']=normalize(text+0.1*semantic,dim=-1).float()
        return result
