"""Split the incoming class key and value while fixing other senders."""
import hashlib
import numpy as np
import torch as t
from torch.nn import functional as F
from pathlib import Path
from allpatch import Images,load,paths,query_stream
from ink_paths import Paths,kv
from selcore import init,save
from cr_propose import file_hash


class Four(Paths):
    def one(self,rgb):
        if rgb.shape!=(224,224,3) or rgb.dtype!=t.uint8:raise ValueError("one sketch")
        source=self.begin(rgb[None])
        z=source[1:,0].expand(4,-1,-1).contiguous()
        for b,base in zip(self.L[:11],self.fixed):
            ext=kv(b,source)
            source=b(source)
            sk,sv=ext.unbind()
            wk,wv=t.cat((base[:,:,:1],ext[:,:,1:]),2).unbind()
            k=t.stack((wk,sk,wk,sk),0)
            v=t.stack((wv,wv,sv,sv),0)
            h=F.linear(b.ln_1(z),b.attn.in_proj_weight,b.attn.in_proj_bias)
            q,own_k,own_v=h.view(4,49,3,12,64).permute(2,0,3,1,4).unbind()
            logits=t.where(self.diag,(q*own_k).sum(-1,keepdim=True),q@k.mT)
            weight=(logits/8).softmax(-1)
            self_w=weight[:,:,:,1:].diagonal(dim1=-2,dim2=-1).unsqueeze(-1)
            m=weight.masked_fill(self.diag,0.)@v+self_w*own_v
            z=z+b.attn.out_proj(m.transpose(1,2).reshape(4,49,768))
            z=z+b.mlp(b.ln_2(z))
        ink=(255-rgb.reshape(7,32,7,32,3)).sum((1,3,4)).flatten()
        return self.project(z),ink


def direct(m,rgb,i,case):
    x=m.begin(rgb[None])
    w=m.begin(m.white[None])
    z=x[i:i+1]
    for b in m.L[:11]:
        u=x.clone()
        u[i:i+1]=z
        k,v=u.clone(),u.clone()
        if not case&1:k[:1]=w[:1]
        if not case&2:v[:1]=w[:1]
        z=z+b.attn(b.ln_1(z),b.ln_1(k),b.ln_1(v),need_weights=False)[0]
        z=z+b.mlp(b.ln_2(z))
        x,w=b(x),b(w)
    return m.project(z[0,0])


@t.inference_mode()
def run(m,j):
    _,_,_,files,_=paths('sketchy_'+j)
    n=len(files)
    err=[]
    for ix in [0,n//2,n-1]:
        rgb=Images(files)[ix].cuda()
        z,_=m.one(rgb)
        for pos in (1,25,49):
            for cond in range(4):
                err.append((z[cond,pos-1]-direct(m,rgb,pos,cond)).abs().max())
    test=t.stack(err).max().item()
    print("MHA reference",len(err),test)
    assert test<1e-4
    inp=Path('ce_tokens'+j+'.npy')
    token=file_hash(inp)
    prior=Path('ce_tokens.log').read_text()
    assert token in prior
    ref=np.load(inp,mmap_mode='c')
    path=Path('cond'+j+'.npy')
    assert not path.exists()
    data=np.lib.format.open_memmap(path,mode='w+',dtype='float32',shape=(n,3,49,512))
    h=hashlib.sha256()
    ink=[]
    start=0
    worst=t.zeros(2,device='cuda')
    for z,mass in query_stream(m,files,h):
        sl=slice(start,start+len(z))
        worst=t.maximum(worst,t.stack([(t.from_numpy(ref[sl,1:]).cuda()-z[:,3]).abs().amax(),
                                        (z.norm(dim=-1)-1).abs().amax()]))
        data[sl]=z[:,:3].cpu().numpy()
        ink.append(mass.cpu().numpy())
        start+=len(z)
        if start%2048==0:print(j,start,n)
    data.flush()
    del data
    assert start==n and h.hexdigest() in prior and worst.amax()<1e-4
    mass=Path('cond_ink'+j+'.npy')
    np.save(mass,np.concatenate(ink))
    save('cond_encode',j,dict(device=t.cuda.get_device_name(),rgb=h.hexdigest(),n=n,tokens=token,
            ink=file_hash(mass),scenarios=file_hash(path),max_errors=worst.tolist(),direct=test,tests=len(err)))

if __name__=='__main__':
    init()
    with t.inference_mode():
        model=Four(load())
        for j in '12':run(model,j)
    print('DONE')
