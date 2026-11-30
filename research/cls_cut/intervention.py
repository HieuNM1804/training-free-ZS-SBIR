import torch
from torch.nn.functional import linear

def altered(probability,value,mode):
    native=probability@value;out=native.clone()
    length=probability.shape[-1];rows=torch.arange(1,length,device=value.device)
    sources=rows if mode=='self_cut' else torch.zeros_like(rows)
    mass=probability[:,:,rows,sources]
    removed=mass[...,None]*value[:,:,sources,:]
    out[:,:,1:,:]=native[:,:,1:,:]-removed
    if mode!='value_cut':
        denominator=1-mass;assert denominator.min()>1e-6
        out[:,:,1:,:]/=denominator[...,None]
    return out

class Intervention:
    def __init__(self,model):
        self.mode='native';self.stats={};self.handles=[]
        for index,block in enumerate(model.visual.transformer.resblocks):
            self.handles.append(block.attn.register_forward_hook(self.hook(index)))

    def hook(self,index):
        def apply(module,args,output):
            x=args[0];length,batch,width=x.shape;heads=module.num_heads;dim=width//heads
            q,k,v=linear(x,module.in_proj_weight,module.in_proj_bias).chunk(3,dim=-1)
            reshape=lambda a:a.permute(1,0,2).reshape(batch,length,heads,dim).permute(0,2,1,3)
            q,k,v=map(reshape,(q,k,v));logits=q@k.transpose(-1,-2)/dim**.5;probability=logits.softmax(-1)
            if self.mode=='native':
                cls=probability[:,:,1:,0];self_mass=probability.diagonal(dim1=-2,dim2=-1)[:,:,1:]
                self.stats.setdefault(index,[]).append(torch.stack([cls.mean(),self_mass.mean(),cls.max(),self_mass.max()]).detach().cpu())
                return output
            if self.mode=='terminal':
                if index!=11:return output
                mode='cls_cut'
            else:
                if index==11:return output
                mode=self.mode
            if mode=='value_cut':changed=altered(probability,v,mode)
            else:
                # Direct masked softmax avoids cancellation when an edge carries nearly all mass.
                masked=logits.clone();rows=torch.arange(1,length,device=x.device)
                sources=rows if mode=='self_cut' else torch.zeros_like(rows)
                masked[:,:,rows,sources]=-torch.inf;changed=masked.softmax(-1)@v
            change=changed-probability@v
            change[:,:,0]=0
            change=change.permute(2,0,1,3).reshape(length,batch,width)
            correction=linear(change,module.out_proj.weight,None)
            return output[0]+correction,output[1]
        return apply

    def close(self):
        for handle in self.handles:handle.remove()

def fixture():
    rng=torch.Generator().manual_seed(42)
    logits=torch.randn(2,3,6,6,generator=rng,dtype=torch.float64)
    values=torch.randn(2,3,6,4,generator=rng,dtype=torch.float64)
    probability=logits.softmax(-1);errors={}
    for mode in ['value_cut','cls_cut','self_cut']:
        modified=logits.clone();rows=torch.arange(1,6);sources=rows if mode=='self_cut' else torch.zeros_like(rows)
        if mode=='value_cut':
            masked=probability.clone();masked[:,:,rows,sources]=0;expected=masked@values
        else:
            modified[:,:,rows,sources]=-torch.inf;expected=modified.softmax(-1)@values
        actual=altered(probability,values,mode);error=float((actual-expected).abs().max())
        assert error<1e-12;errors[mode]=error
    return errors
