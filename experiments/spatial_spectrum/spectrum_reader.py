"""Observe native spatial energy without modifying any activation."""
import torch
from torch.nn.functional import normalize

NAMES=['dc_rms','ac_rms','non_dc_fraction','spectral_centroid','neighbor_ratio','patch_cosine']


def profile(tokens):
    x=tokens[1:].permute(1,0,2).double();assert x.shape[1]==49
    mean=x.mean(1,keepdim=True);ac=x-mean
    dc=mean.square().mean((1,2));energy=ac.square().mean((1,2))
    ratio=energy/(dc+energy).clamp_min(1e-30)
    grid=x.reshape(len(x),7,7,-1)
    power=torch.fft.fft2(grid,dim=(1,2),norm='ortho').abs().square().sum(-1)
    total=power.sum((1,2));ac_power=power.clone();ac_power[:,0,0]=0
    non_dc=ac_power.sum((1,2))
    error=float((ratio-non_dc/total.clamp_min(1e-30)).abs().max());assert error<1e-10
    frequency=torch.fft.fftfreq(7,device=x.device,dtype=torch.float64)
    radius=frequency[:,None].square()+frequency[None,:].square()
    resolved=non_dc>64*torch.finfo(torch.float64).eps*total
    centroid=torch.where(resolved,(ac_power*radius).sum((1,2))/non_dc.clamp_min(1e-30),0.)
    neighbor=((grid[:,1:]-grid[:,:-1]).square().mean((1,2,3))+(grid[:,:,1:]-grid[:,:,:-1]).square().mean((1,2,3)))/2
    unit=normalize(x,dim=-1)
    similarity=(unit.sum(1).square().sum(-1)-unit.square().sum((1,2)))/(49*48)
    return torch.stack([dc.sqrt(),energy.sqrt(),ratio,centroid,neighbor/energy.clamp_min(1e-30),similarity],-1).cpu(),error


class SpectrumReader:
    def __init__(self,model):
        self.model=model;self.handles=[];self.state={}
        for i,block in enumerate(model.visual.transformer.resblocks):
            self.handles.append(block.register_forward_pre_hook(self.capture(i,'input',True)))
            self.handles.append(block.register_forward_hook(self.capture(i,'output')))
            self.handles.append(block.attn.register_forward_hook(self.capture(i,'attention')))
            self.handles.append(block.mlp.register_forward_hook(self.capture(i,'mlp')))

    def capture(self,index,key,pre=False):
        def hook(module,args,output=None):
            value=args[0] if pre else (output[0] if key=='attention' else output)
            self.state[index,key]=profile(value.detach())
        return hook

    @torch.inference_mode()
    def __call__(self,pixels):
        self.state={};native=normalize(self.model.encode_image(pixels).float(),dim=-1)
        values={key:torch.stack([self.state[i,key][0] for i in range(12)],1) for key in ['attention','mlp']}
        values['residual']=torch.stack([self.state[0,'input'][0]]+[self.state[i,'output'][0] for i in range(12)],1)
        return native,values,max(v[1] for v in self.state.values())

    def close(self):
        for handle in self.handles:handle.remove()
