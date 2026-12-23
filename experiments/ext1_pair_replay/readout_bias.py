from pathlib import Path
import torch,numpy as np
from .head_pairs import io,freeze

@torch.inference_mode()
def run():
    io.setup();v,old,op,log=freeze.cached('sketch')
    d={k:t.double() for k,t in op.items()}
    ck=next(Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32').rglob('ViT-B-32.pt'))
    reader=io.visual.VisualReadouts(ck);layer=reader.blocks[-1];att=layer.attn
    b1=freeze.linear(att.in_proj_weight[1536:].double()@layer.ln_1.bias.double(),d)
    b2=freeze.linear(att.in_proj_bias[1536:].double(),d)
    v3=att.out_proj.bias.double();b3=((v3-v3.mean())*d['gain'])@d['proj']
    b4=reader.visual.ln_post.bias.double()@d['proj'];B=torch.stack([b1,b2,b3,b4])
    u=[];n=[]
    for i in range(0,len(v),96):
        sl=slice(i,i+96);t=v[sl].cuda().double();q=freeze.pool(t,old['attention'][sl].cuda().double(),d)
        n.append(q.norm(dim=1,keepdim=True));u.append(freeze.linear(t.mean(2).flatten(1),d)/n[-1])
    _,gl,src=io.labels();ids,j=src.unique(return_inverse=True);c=gl[ids].cuda();j=j.cuda()
    def mean(z):
        a=z.new_zeros(len(ids),512);a.index_add_(0,j,z/j.bincount()[j,None]);h=torch.stack([a[c==k].mean(0) for k in range(25)])
        return ((h.sum(0)-h[c]+(100*h[c]-a)/99)/25)[j]
    T=torch.stack([mean(old['visual'].cuda().double()),mean(torch.cat(u))])
    g=freeze.source('photo')[0]['visual'].cuda().double();g=g-g.mean(0);H=g.T@g/len(g)
    outputs=[];err=0.
    for A in (H,torch.eye(512,device='cuda',dtype=torch.double)):
        def power(x):return ((x@A)*x).sum(-1)
        values=[power(T),power(T+(b2+b3)/torch.cat(n))]
        for W in ((b2+b3)[None],B[1:],B):
            a=(T@A@W.T)@torch.linalg.inv((W@A@W.T).cpu()).cuda()
            diff=T-a@W;err=max(err,float((diff@A@W.T).abs().max()));values.append(power(diff))
        outputs.append(torch.stack(values))
    assert err<1e-7
    np.savez_compressed(io.OUT/'readout_bias.npz',x=torch.stack(outputs).cpu().numpy(),err=err,code=io.sha(__file__),cache=log['sha256'],gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
