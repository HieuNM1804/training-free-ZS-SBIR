import torch
import torch.nn.functional as F

def edit(activation,indices,relocate):
    out=activation.clone();values=activation[:,:,indices]
    high=values.amax(dim=(0,2));low=values.amin(dim=(0,2))
    value=torch.where(high.abs()>low.abs(),high,low)
    out[1:50,:,indices]=0
    if relocate:out[-1,:,indices]=value[:,None]
    return out

def describe(x,extra):
    patches=x[1:50].permute(1,0,2);c=patches-patches.mean(-1,keepdim=True)
    energy=c.square();var=energy.mean(-1)
    kurt=c.pow(4).mean(-1)/var.square().clamp_min(1e-30)-3
    ids=kurt.argmax(1);rows=torch.arange(len(patches),device=x.device)
    selected=energy[rows,ids]
    fraction=selected.topk(4,dim=-1).values.sum(-1)/selected.sum(-1).clamp_min(1e-30)
    reg=x[-1].norm(dim=-1) if extra else torch.zeros_like(fraction)
    return torch.stack([fraction,kurt[rows,ids],patches[rows,ids].norm(dim=-1),reg],-1).cpu()

class Reader:
    def __init__(self,model,selected):self.v=model.visual;self.selected=selected

    @torch.inference_mode()
    def __call__(self,image,mode):
        v=self.v;x=v.conv1(image).flatten(2).permute(0,2,1)
        cls=v.class_embedding[None,None,:].expand(len(x),1,-1)
        x=torch.cat((cls,x),1)+v.positional_embedding
        extra=mode in ['extra_only','relocate','shifted']
        if extra:x=torch.cat((x,torch.zeros_like(x[:,:1])),1)
        x=v.ln_pre(x).permute(1,0,2);self.stats=[]
        for layer,block in enumerate(v.transformer.resblocks):
            ids=self.selected.get(layer,[])
            if ids and mode in ['delete','relocate','shifted']:
                if mode=='shifted':ids=[(i+137)%3072 for i in ids]
                hook=block.mlp.gelu.register_forward_hook(lambda m,a,out,ids=ids:edit(out,ids,extra))
                try:x=block(x)
                finally:hook.remove()
            else:x=block(x)
            if layer in [9,11]:self.stats.append(describe(x,extra))
        self.stats=torch.stack(self.stats,1)
        return F.normalize(v.ln_post(x[0])@v.proj,dim=-1)
