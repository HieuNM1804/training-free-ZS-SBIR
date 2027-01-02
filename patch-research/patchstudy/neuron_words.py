"""Fixed patch attention, one CLIP forward. Read the penultimate MLP via final values."""
from marginal_encode import Readouts,load,paths,Images,data,t,np,save,init,verified,Path,C,hashlib,time
from encoder import center
import torch.nn.functional as F


def project(m,z):
    return (center(z) * m.v.ln_post.weight.double()) @ m.v.proj.double()


def directions(m):
    cols=m.L[10].mlp.c_proj.weight.T.double()
    val=(center(cols)*m.L[11].ln_1.weight.double())@m.wv.double().T
    vals=val.view(len(val),12,64).transpose(0,1)
    out=vals@m.W.double().T.view(12,64,768)
    return project(m,out).flatten(0,1).contiguous()


def vocab(d,T):
    size=d.norm(dim=1)
    assert size.min()>0
    u=d/size[:,None]
    bank=t.empty((2,len(u),len(T)),device=T.device,dtype=t.double)
    for i in range(0,len(u),768):
        sl=slice(i,i+768)
        x=(90*u[sl])@T.T
        bank[0,sl]=x.softmax(1)
        bank[1,sl]=(-x).softmax(1)
    rng=np.random.default_rng(42)
    shuffled=np.stack([rng.permutation(3072)+3072*h for h in range(12)]).ravel()
    return size,u,bank,t.tensor(shuffled,device=d.device)


def coefficients(m,raw):
    x=m.begin(raw)
    for b in m.L[:10]:x=b(x)
    b=m.L[10]
    z=x+b.attention(b.ln_1(x))
    mlp=b.mlp
    act=mlp.gelu(mlp.c_fc(b.ln_2(z)))
    x=z+mlp.c_proj(act)
    a,val=m.read(x)
    full=m.message(m.pool(a,val))
    scale=(x[1:].double().var(-1,correction=0).T+m.L[11].ln_1.eps).rsqrt()
    w=a.double()*scale[:,None]
    r=act[1:].transpose(0,1).double()
    coeff=(w@r).flatten(1)
    return full,coeff,(r,w)


def verify(m,rt,coeff,d):
    act,w=rt
    patch=act@m.L[10].mlp.c_proj.weight.double().T
    val=(center(patch)*m.L[11].ln_1.weight.double())@m.wv.double().T
    h=t.einsum('bhp,bphd->bhd',w,val.view(len(w),49,12,64))
    independent=project(m,h.flatten(1)@m.W.double().T)
    err=float((coeff@d-independent).abs().max())
    assert err<1.e-9
    return err


def terms(coeff,ids,T,bank):
    size,u,P,perm=bank
    w=coeff*size
    w=w/w.abs().sum(1,True)
    a=w.clamp_min(0)
    b=(-w).clamp_min(0)
    def read(a,b):
        out=a@P[0]+b@P[1]
        assert (out.sum(1)-1).abs().max()<1.e-9
        return out.gather(1,ids)
    return t.stack([read(a,b),read(a[:,perm],b[:,perm]),(F.normalize(w@u)@T.T).gather(1,ids)],1)


def extract(j,m,T,f,ids,d,bank):
    _,_,_,files,_=paths('sketchy_'+j)
    digest=hashlib.sha256()
    rows=[]
    checks=[]
    n=0
    for x in data.threaded_batches(Images(files),128,10,True):
        digest.update(x.numpy())
        sl=slice(n,n+len(x))
        full,c,rt=coefficients(m,x.cuda(non_blocking=True))
        e=float((f[sl]-full).abs().max())
        assert e<2.e-4
        z=terms(c,ids[sl],T,bank)
        checks.append([e,verify(m,rt,c,d),0.])
        if n==0:
            raw=x.cuda()
            seq=t.tensor([2,1,0,2,1],device=f.device)
            other=terms(coefficients(m,raw[seq])[1],ids[seq],T,bank)
            one=terms(coefficients(m,raw[:1])[1],ids[:1],T,bank)
            v=max(float((other-z[seq]).abs().max()),float((one-z[:1]).abs().max()))
            assert v<2.e-4
            checks[-1][-1]=v
        rows.append(z)
        if n%4096==0:print(j,'sketch',n,checks[-1],flush=True)
        n+=len(x)
    assert digest.hexdigest() in Path('ce_tokens.log').read_text() and n==len(f)
    return t.cat(rows),dict(rgb=digest.hexdigest(),checks=np.max(checks,axis=0).tolist())

def run(j,m,d,bank,T):
    from stable_terms import features,prefix
    start=time.monotonic()
    f,h,Q,B,T0,V,sha=features(j)
    assert t.equal(T,T0.double())
    ids=prefix(Q,T)[:,32:].contiguous()
    z,ck=extract(j,m,T,f,ids,d,bank)
    dst=Path('neuron_words'+j+'.npz')
    assert not dst.exists()
    np.savez(dst,z=z.cpu().numpy(),ids=ids.cpu().numpy())
    with dst.open('rb') as file:h=hashlib.file_digest(file,'sha256').hexdigest()
    save('neuron_words',j,dict(sha=h,inputs=sha,check=ck,workers=10,seed=42,
        checkpoint=C['checkpoint'],seconds=time.monotonic()-start,peak=t.cuda.max_memory_allocated(),
        device=t.cuda.get_device_name()))


if __name__=='__main__':
    init()
    with t.inference_mode():
        m=Readouts(load())
        d=directions(m)
        verified(('t_ce.npy','ce_language'))
        T=t.tensor(np.load('t_ce.npy'),device='cuda',dtype=t.double)
        bank=vocab(d,T)
        for j in '12':run(j,m,d,bank,T)
    print('DONE')
