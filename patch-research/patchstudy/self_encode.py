"""Final within-image attention paths. All features come from the same single input."""
from without_fp31 import Readouts,load,paths,Images,data
from direct_core import init,save,verified,t,np
from pathlib import Path
from gallery import C
import time,hashlib
import torch.nn.functional as F

PATHS=('qk','qq','kk','vv','qk_sum')
MODES=('fp',*PATHS,*('diag_'+k for k in PATHS))
PAIRS=dict(fp=(0,0))
for i,key in enumerate(PATHS,1):
    for side,a,b in [('sketch',i,0),('photo',0,i),('both',i,i)]:
        PAIRS[key+'_'+side]=(a,b)
    PAIRS['diag_'+key]=(i+len(PATHS),)*2


def read(m,rgb,audit=False):
    x=m.stem(rgb)
    alpha,v=m.read(x)
    b=m.L[11]
    z=b.ln_1(x[1:]).transpose(0,1)
    y=F.linear(z,b.attn.in_proj_weight,b.attn.in_proj_bias)
    q,k,u=y.view(len(z),49,3,12,64).permute(2,0,3,1,4).unbind(0)
    def att(a,b):return ((a@b.mT)/8).softmax(-1)
    qq,kk=att(q,q),att(k,k)
    A=(att(q,k),qq,kk,att(u,u),.5*(qq+kk))
    def pool(r):return m.message(m.pool(r,v))
    fp=pool(alpha)
    embeds,controls,stats=[],[],[]
    for w in A:
        d=w.diagonal(dim1=-2,dim2=-1)
        r=(alpha.unsqueeze(2)@w).squeeze(2)
        off=alpha*(1-d)
        control=alpha*d+(off.sum(-1,True)-off)/48
        code=pool(r)
        embeds.append(code)
        controls.append(pool(control))
        stats.append(t.stack([d.mean((-2,-1)),(d*alpha).sum(-1).mean(1),
                     (r-alpha).abs().sum(-1).mean(1)/2,(code*fp).sum(1)],1))
        if audit:
            mix=w@v.view(len(z),49,12,64).transpose(1,2)
            alt=m.message((alpha.unsqueeze(2)@mix).reshape(len(z),768))
            same=t.eye(49,device=w.device)
            null=t.diag_embed(d)+(1-same)*((1-d)/48).unsqueeze(-1)
            assert (alt-code).abs().max()<2.e-5
            assert ((alpha.unsqueeze(2)@null).squeeze(2)-control).abs().max()<1.e-6
            assert (r.sum(-1)-1).abs().max()<1.e-6
    return t.stack([fp,*embeds,*controls],1),t.stack(stats,1)


def run(j,m):
    start=time.monotonic()
    _,g,_,q,_=paths('sketchy_'+j)
    a,b='ce_tokens'+j+'.npy','photo'+j+'.npy'
    sha={a:verified((a,'ce_tokens')),b:verified((b,'gallery_fp'))}
    old=np.load(a,mmap_mode='r')[:,0]
    h=np.load(b).T
    files={}
    for tag,ds in [('sketch',q),('photo',g)]:
        rgb=hashlib.sha256()
        rows=[]
        for raw in data.threaded_batches(Images(ds),96,10,True):
            rgb.update(raw.numpy())
            rows.append([x.cpu() for x in read(m,raw.cuda(non_blocking=True),not rows)])
        c,w=[t.cat(z) for z in zip(*rows)]
        if tag=='sketch':
            assert rgb.hexdigest() in Path('ce_tokens.log').read_text()
            err=abs(c[:,0].numpy()-old).max()
        else:
            assert rgb.hexdigest()==C['coverage']['sketchy_'+j][2]
            err=abs(c[:,0].numpy()-h).max()
        assert err<2.e-4 and (c.norm(dim=2)-1).abs().max()<1.e-5
        fn=Path('self_'+tag+j+'.npy')
        assert not fn.exists()
        np.save(fn,c.numpy())
        with fn.open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
        print(fn,digest,flush=True)
        files[tag]=dict(sha=digest,n=len(ds),max_error=float(err),rgb=rgb.hexdigest(),
            stats=dict(zip(PATHS,w.double().mean(0).tolist())))
    save('self_encode',j,dict(inputs=sha,files=files,seed=42,keys=MODES,checkpoint=C['checkpoint'],
        stats=['diagonal','alpha_weighted_diagonal','total_variation','cosine_vs_fp'],
        seconds=time.monotonic()-start,workers=10,device=t.cuda.get_device_name(),peak=t.cuda.max_memory_allocated()))


if __name__=='__main__':
    init()
    with t.inference_mode():
        m=Readouts(load())
        for j in '12':run(j,m)
    print('DONE')
