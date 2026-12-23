"""Joint public-text geometry selection on a fixed lexical vocabulary."""
import torch
from torch.nn.functional import normalize
from text_common_geometry import TextCommonGeometry

class TextCommonJoint(TextCommonGeometry):
    @torch.inference_mode()
    def __init__(self,encoder,words,**options):
        super().__init__(encoder,words,**options)
        from text_common import P
        bank=torch.load(P/'public-lexicon.pt',weights_only=True)
        ids=self.subset.cpu()
        source=bank['source'][ids].cuda().double();target=bank['target'][ids].cuda().double()
        _,_,vh=torch.linalg.svd(source-target,full_matrices=False);domain_axes=vh.T.contiguous()
        self.sources={};self.outputs={}
        for rank in [0,4,16,32]:
            domain=domain_axes[:,:rank]
            first=normalize(source-(source@domain)@domain.T,dim=-1)
            _,_,vh=torch.linalg.svd(first,full_matrices=False)
            for count in [0,1,2]:
                common=vh[:count].T.contiguous()
                text=normalize(first-(first@common)@common.T,dim=-1)
                _,s,axes=torch.linalg.svd(text,full_matrices=False)
                basis=axes.T.contiguous();s=s.square()/len(text)
                scale=(s+0.1*s.max()).pow(-0.125)
                self.sources[(rank,count)]=(domain,common,basis,scale,normalize((text@basis)*scale,dim=-1))
        _,_,vh=torch.linalg.svd(target,full_matrices=False)
        for rank in [1,2,4]:
            axes=vh[:rank].T.contiguous();text=normalize(target-(target@axes)@axes.T,dim=-1)
            _,s,axes=torch.linalg.svd(text,full_matrices=False);s=s.square()/len(text)
            self.outputs[rank]=(text,axes.T.contiguous(),(s+0.1*s.max()).pow(-0.5))

    @torch.inference_mode()
    def variants(self,sketches):
        raw=normalize(sketches.double(),dim=-1);result={}
        for (rank,count),(domain,common,basis,scale,atoms) in self.sources.items():
            q=normalize(raw-(raw@domain)@domain.T,dim=-1)
            semantic=normalize(q-(q@common)@common.T,dim=-1)
            q=normalize((semantic@basis)*scale,dim=-1)
            scores,ids=(q@atoms.T).topk(32,dim=-1);weights=(30*scores).softmax(-1)
            for tr,(target,basis,scale) in self.outputs.items():
                rows=[]
                for lo in range(0,len(q),128):rows.append((weights[lo:lo+128,:,None]*target[ids[lo:lo+128]]).sum(1))
                text=torch.cat(rows);text=normalize(((text@basis)*scale)@basis.T,dim=-1)
                result[f'commonjoint_{rank}x{count}x{tr}']=normalize(text+0.1*semantic,dim=-1).float()
        return result
