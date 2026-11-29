"""Frozen value-output spectral control, with unchanged QK and affine terms."""
import torch
from torch.nn.functional import linear

class ValueSpectrum:
    def __init__(self,model,layers=(6,9,10)):
        self.mode='native';self.site=9;self.rank=64;self.matrices={};self.energy={};self.handles=[]
        gen=torch.Generator(device='cuda').manual_seed(42)
        for j in layers:
            a=model.visual.transformer.resblocks[j].attn
            width=a.embed_dim;d=width//a.num_heads
            kept={k:[] for k in (16,32,48,64)};random={k:[] for k in kept};fractions={k:[] for k in kept}
            for h in range(a.num_heads):
                v=a.in_proj_weight[2*width+h*d:2*width+(h+1)*d].float()
                o=a.out_proj.weight[:,h*d:(h+1)*d].float()
                qo,ro=torch.linalg.qr(o);qv,rv=torch.linalg.qr(v.T)
                u,s,_=torch.linalg.svd(ro@rv.T,full_matrices=False)
                u=qo@u;order=torch.randperm(d,device='cuda',generator=gen)
                for k in kept:
                    b=u[:,:k];r=u[:,order[:k]]
                    kept[k].append(b@(b.T@o)-o)
                    random[k].append(r@(r.T@o)-o)
                    fractions[k].append(float(s[:k].square().sum()/s.square().sum()))
            self.energy[j]=fractions
            for k in kept:
                self.matrices[j,'leading',k]=torch.stack(kept[k])
                self.matrices[j,'random',k]=torch.stack(random[k])
            self.handles.append(a.register_forward_hook(self.hook(j)))

    def hook(self,j):
        def run(module,args,output):
            if self.mode=='native' or j!=self.site:return output
            x=args[0].float();length,batch,width=x.shape
            heads=module.num_heads;dim=width//heads
            q,k,_=linear(x,module.in_proj_weight.float(),module.in_proj_bias.float()).chunk(3,-1)
            v=linear(x,module.in_proj_weight[2*width:].float(),None)
            reshape=lambda t:t.permute(1,0,2).reshape(batch,length,heads,dim).permute(0,2,1,3)
            attn=(reshape(q)@reshape(k).transpose(-1,-2)/dim**.5).softmax(-1)
            pooled=attn@reshape(v)
            correction=torch.einsum('bhld,hod->lbo',pooled,self.matrices[j,self.mode,self.rank])
            return output[0]+correction.to(output[0].dtype),output[1]
        return run

    def set(self,mode,site,rank=64):self.mode=mode;self.site=site;self.rank=rank
    def close(self):
        for h in self.handles:h.remove()
