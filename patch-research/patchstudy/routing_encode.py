"""Reconstruct the FP readout at each patch from a single original query in each modality."""
from fp_reflect_encode import Readouts,tokens,load,paths,Images,data
from direct_core import init,save,verified,t,np
from pathlib import Path
from gallery import C
import time,hashlib
import torch.nn.functional as F


KEYS=('fp','native_q','uniform','fp_one','native_one','near')


def read(m,rgb):
    x=m.stem(rgb)
    alpha,v=m.read(x)
    b=m.L[11]
    wq,wk,_=b.attn.in_proj_weight.chunk(3)
    bias=b.attn.in_proj_bias[:768]
    z=b.ln_1(x)
    q=F.linear(z[0],wq,bias).view(-1,12,64)
    k=F.linear(z[1:].transpose(0,1),wk).view(-1,49,12,64).transpose(1,2)
    beta=((q.unsqueeze(2)@k.mT).squeeze(2)/8).softmax(2)
    f=m.message(m.pool(alpha,v))
    p=m.message(v)
    cos=(p*f[:,None]).sum(2)
    scores=t.stack([alpha.mean(1),beta.mean(1),cos],1)
    sel=scores.argmax(2)
    row=t.arange(len(x[0]),device=f.device)
    codes=t.stack([f,m.message(m.pool(beta,v)),m.message(v.mean(1)),
                   *(p[row,i] for i in sel.unbind(1))],1)
    return codes,p,scores


def check(j,m,files,photo,code,n=8):
    def get(ds,ids):
        src=Images([ds[i] for i in ids])
        return t.stack([src[i] for i in range(len(ids))]).cuda()
    def calc(iq,ig):
        z,_,_=read(m,get(files,iq))
        h=tokens(m,get(photo,ig))[:,0]
        return z@h.T
    iq=np.linspace(0,len(files)-1,n,dtype=int).tolist()
    ig=((np.linspace(0,len(photo)-1,n,dtype=int)+9)%len(photo)).tolist()
    h=t.from_numpy(np.load('photo'+j+'.npy').T.copy()).cuda()
    ref=code[iq].cuda()@h.T
    high=ref.argmax(2).flatten().tolist()
    k=len(high)
    a=t.cat([calc([u],[v]) for u,v in zip(iq,ig)])[:,:,0]
    p=calc(iq,ig)
    c=calc(iq[::-1]+iq[:3],high+ig[::-1]+ig)
    d=calc(iq,high+ig)
    e=calc(iq[::-1]+iq,ig)
    err=[a-p.diagonal(dim1=0,dim2=2).T,p-ref[:,:,ig],p-c[:n,:,k:k+n].flip([0,2]),
         p-c[:n,:,k+n:].flip(0),p[:3]-c[n:,:,k+n:],p-d[:,:,k:],d-ref[:,:,high+ig],
         p-e[n:],p-e[:n].flip(0)]
    mx=t.stack([z.abs().amax(0) if z.ndim==2 else z.abs().amax((0,2)) for z in err]).amax(0)
    assert float(mx.max())<2.e-4,mx
    return dict(max_abs=dict(zip(KEYS,mx.tolist())),pairs=n,tol=2.e-4,
                higher=(ref.amax(2)>ref[:,:,ig].diagonal(dim1=0,dim2=2).T).sum(0).tolist())


def run(j,m):
    start=time.monotonic()
    _,g,_,q,_=paths('sketchy_'+j)
    ids=[i for i,p in enumerate(g) if not p.stem.startswith('ext_')]
    # Query lists are handled independently. The encoder never receives pair membership.
    a,b='ce_tokens'+j+'.npy','photo'+j+'.npy'
    sha={a:verified((a,'ce_tokens')),b:verified((b,'gallery_fp'))}
    old=np.load(a,mmap_mode='r')
    h=np.load(b).T
    files={}
    for tag,ds in [('sketch',q),('source',[g[i] for i in ids])]:
        rgb=hashlib.sha256()
        rows=[]
        for raw in data.threaded_batches(Images(ds),96,10,True):
            rgb.update(raw.numpy())
            rows.append([x.cpu() for x in read(m,raw.cuda(non_blocking=True))])
        c,p,w=[t.cat(z) for z in zip(*rows)]
        if tag=='sketch':
            assert rgb.hexdigest() in Path('ce_tokens.log').read_text()
            err=max(abs(c[:,0].numpy()-old[:,0]).max(),abs(p.numpy()-old[:,1:]).max())
        else:err=abs(c[:,0].numpy()-h[ids]).max()
        assert err<2.e-4
        ck=check(j,m,ds,g,c)
        fn=Path('routing_'+tag+j+'.npz')
        assert not fn.exists()
        np.savez(fn,c=c.numpy(),p=p.numpy(),w=w.numpy())
        with fn.open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
        print(fn,digest,flush=True)
        files[tag]=dict(sha=digest,n=len(ds),max_error=float(err),rgb=rgb.hexdigest(),check=ck)
    save('routing_encode',j,dict(inputs=sha,files=files,seed=42,keys=KEYS,checkpoint=C['checkpoint'],
        seconds=time.monotonic()-start,workers=10,device=t.cuda.get_device_name(),peak=t.cuda.max_memory_allocated()))


if __name__=='__main__':
    init()
    with t.inference_mode():
        m=Readouts(load())
        for j in '12':run(j,m)
    print('DONE')
