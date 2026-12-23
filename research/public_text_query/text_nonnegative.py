"""Independent nonnegative text decomposition; fixed atoms and no gradients."""
import torch
from torch.nn.functional import normalize
from text_spectral import TextSpectral

class TextNonnegative(TextSpectral):
    def __init__(self,encoder,words,geometry='joint_4x1x2',spectral='spectral_0.25x0.1',**unused):
        super().__init__(encoder,words,geometry=geometry)
        power,floor=map(float,spectral.split('_')[1].split('x'))
        self.scale=(self.spectrum+floor*self.spectrum.max()).pow(-power/2)
        self.atoms=normalize(self.dictionary_coordinates*self.scale,dim=-1)
        self.maximum_kkt=0.0

    def prepare(self,sketches):
        axis=self.source_axis;common=self.common_axis
        q=normalize(sketches.double()-(sketches.double()@axis)@axis.T,dim=-1)
        q=normalize(q-(q@common)@common.T,dim=-1)@self.basis
        return normalize(q*self.scale,dim=-1)

    @torch.inference_mode()
    def encode_selected(self,sketches,name):
        count,penalty=map(float,name.split('_')[1].split('x'));count=int(count)
        outputs=[]
        for block in sketches.split(64):
            q=self.prepare(block)
            scores,ids=(q@self.atoms.T).topk(count,dim=-1)
            atoms=self.atoms[ids]
            gram=atoms@atoms.transpose(1,2)
            eye=torch.eye(count,dtype=q.dtype,device=q.device)
            gram=gram+0.01*eye
            rhs=scores-penalty*scores[:,:1].clamp_min(0)
            inverse=torch.linalg.inv((gram+eye).cpu()).to(q.device)
            z=torch.zeros_like(rhs);dual=z.clone()
            for iteration in range(2048):
                x=(inverse@(rhs+z-dual).unsqueeze(-1)).squeeze(-1)
                next_z=(x+dual).clamp_min(0)
                dual=dual+x-next_z
                delta=(next_z-z).abs().max();z=next_z
                if iteration%32==31 and delta<1e-9 and (x-z).abs().max()<1e-9:break
            gradient=(gram@z.unsqueeze(-1)).squeeze(-1)-rhs
            kkt=torch.where(z>1e-7,gradient.abs(),(-gradient).clamp_min(0)).max()
            assert kkt<1e-5, ('sparse decomposition did not converge',float(kkt))
            self.maximum_kkt=max(self.maximum_kkt,float(kkt))
            text=(z[:,:,None]*self.targets[ids]).sum(1)
            assert (text.norm(dim=-1)>1e-8).all()
            outputs.append(normalize(text,dim=-1).float())
        return torch.cat(outputs)

    @torch.inference_mode()
    def variants(self,sketches):
        names=[f'nonnegative_{n}x{p}' for n in [16,64] for p in [0.05,0.1,0.25,0.5]]
        return {name:self.encode_selected(sketches,name) for name in names}
