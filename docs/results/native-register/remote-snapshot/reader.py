import torch
import torch.nn.functional as F
from prior_reader import describe

def edit(activation,indices,receiver=None):
    out=activation.clone();values=activation[:,:,indices]
    high=values.amax(dim=(0,2));low=values.amin(dim=(0,2))
    value=torch.where(high.abs()>low.abs(),high,low)
    out[1:,:,indices]=0
    if receiver is not None:
        for i in indices:out[receiver,torch.arange(len(receiver),device=out.device),i]=value
    return out

class Reader:
    def __init__(self,model,selected):self.v=model.visual;self.selected=selected

    @torch.inference_mode()
    def __call__(self,image,mode,receiver=None):
        v=self.v;x=v.conv1(image).flatten(2).permute(0,2,1)
        cls=v.class_embedding[None,None,:].expand(len(x),1,-1)
        x=v.ln_pre(torch.cat((cls,x),1)+v.positional_embedding).permute(1,0,2)
        if mode in ['recycle','shifted_receiver','shifted_neurons']:
            assert receiver is not None and len(receiver)==len(image)
            receiver=receiver.to(x.device)
            if mode=='shifted_receiver':receiver=(receiver-1+17)%49+1
            assert receiver.min()>=1 and receiver.max()<=49
        self.stats=[]
        for layer,block in enumerate(v.transformer.resblocks):
            ids=self.selected.get(layer,[])
            if ids and mode!='native':
                if mode=='shifted_neurons':ids=[(i+137)%3072 for i in ids]
                target=None if mode=='delete' else receiver
                hook=block.mlp.gelu.register_forward_hook(lambda m,a,out,ids=ids,target=target:edit(out,ids,target))
                try:x=block(x)
                finally:hook.remove()
            else:x=block(x)
            if layer in [9,11]:self.stats.append(describe(x,False))
        self.stats=torch.stack(self.stats,1)
        if mode=='native':
            patches=x[1:].permute(1,0,2);c=patches-patches.mean(-1,keepdim=True)
            kurt=c.pow(4).mean(-1)/c.square().mean(-1).square().clamp_min(1e-30)-3
            self.receiver=kurt.argmax(1)+1
        return F.normalize(v.ln_post(x[0])@v.proj,dim=-1)

def fixture():
    x=torch.randn(50,3,3072,generator=torch.Generator().manual_seed(42))
    indices=[4,109,2014];receiver=torch.tensor([1,22,49]);expected=x.clone()
    for b in range(3):
        values=x[:,b,indices];high=values.max();low=values.min();v=high if high.abs()>low.abs() else low
        for neuron in indices:
            for patch in range(1,50):expected[patch,b,neuron]=0
            expected[receiver[b],b,neuron]=v
    actual=edit(x,indices,receiver);error=float((actual-expected).abs().max());assert error==0
    assert torch.equal(actual[0],x[0])
    return dict(explicit_edit_error=error,cls_preserved=True)
