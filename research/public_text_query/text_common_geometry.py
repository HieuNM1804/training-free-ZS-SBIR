"""Public-vocabulary geometry recalibration, with one query-only text vector."""
import torch
from torch.nn.functional import normalize
from text_common_refined import TextCommonRefined

class TextCommonGeometry(TextCommonRefined):
    @torch.inference_mode()
    def __init__(self,encoder,words,**options):
        super().__init__(encoder,words,**options)
        from text_common import P
        bank=torch.load(P/'public-lexicon.pt',weights_only=True)
        ids=self.subset.cpu()
        source=bank['source'][ids].cuda().double()
        target=bank['target'][ids].cuda().double()
        _,_,vh=torch.linalg.svd(source-target,full_matrices=False)
        domain=vh[:4].T.contiguous()
        source=normalize(source-(source@domain)@domain.T,dim=-1)
        _,_,vh=torch.linalg.svd(source,full_matrices=False)
        common=vh[:1].T.contiguous()
        source=normalize(source-(source@common)@common.T,dim=-1)
        _,s,vh=torch.linalg.svd(source,full_matrices=False)
        basis=vh.T.contiguous();s=s.square()/len(source)
        scale=(s+0.1*s.max()).pow(-0.125)
        self.recalibrated=(domain,common,basis,scale,normalize((source@basis)*scale,dim=-1))
        _,_,vh=torch.linalg.svd(target,full_matrices=False)
        axes=vh[:2].T.contiguous();target=normalize(target-(target@axes)@axes.T,dim=-1)
        _,s,vh=torch.linalg.svd(target,full_matrices=False)
        s=s.square()/len(target)
        self.new_target=(target,vh.T.contiguous(),(s+0.1*s.max()).pow(-0.5))

    @torch.inference_mode()
    def variants(self,sketches):
        result={};raw=normalize(sketches.double(),dim=-1)
        old=(self.source_axis,self.common_axis,self.basis,self.input_scale,self.lexical_source[self.subset])
        old_target=(self.lexical_target[self.subset],self.output_basis,self.output_scale)
        for si,source in enumerate([old,self.recalibrated]):
            domain,common,basis,scale,atoms=source
            q=normalize(raw-(raw@domain)@domain.T,dim=-1)
            semantic=normalize(q-(q@common)@common.T,dim=-1)
            q=normalize((semantic@basis)*scale,dim=-1)
            scores,ids=(q@atoms.T).topk(32,dim=-1);weights=(30*scores).softmax(-1)
            for ti,(target,basis,scale) in enumerate([old_target,self.new_target]):
                rows=[]
                for lo in range(0,len(q),128):
                    rows.append((weights[lo:lo+128,:,None]*target[ids[lo:lo+128]]).sum(1))
                text=torch.cat(rows);text=normalize(((text@basis)*scale)@basis.T,dim=-1)
                result[f'commongeometry_{si}x{ti}']=normalize(text+0.1*semantic,dim=-1).float()
        return result
