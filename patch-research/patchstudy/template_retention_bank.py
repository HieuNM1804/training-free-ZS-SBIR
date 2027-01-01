"""Two-way distance to a text decision boundary, computed before loading any images."""
from direct_core import verified,init,save,t,np
from ce_bank import IDBITS,IDSHA
from visual import Transformer,LayerNorm
from gallery import C
from pathlib import Path
from torch.nn.functional import normalize
import os,hashlib,base64


def words():
    ix=np.flatnonzero(np.unpackbits(np.frombuffer(base64.b64decode(IDBITS),np.uint8))).astype('<i4')
    assert len(ix)==32875 and hashlib.sha256(ix.tobytes()).hexdigest()==IDSHA
    return ix


def prompts(ids):
    path=Path(os.environ['FP_CLIP'])
    with path.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==C['checkpoint']
    w=t.jit.load(str(path),map_location='cpu').state_dict()
    att=t.full((8,8),-t.inf).triu_(1)
    enc=Transformer(512,12,8,att)
    enc.load_state_dict({k[12:]:x for k,x in w.items() if k.startswith('transformer.')})
    ln=LayerNorm(512)
    ln.load_state_dict({k[9:]:x for k,x in w.items() if k.startswith('ln_final.')})
    enc=enc.cuda().eval().requires_grad_(False)
    ln=ln.cuda().eval().requires_grad_(False)
    token,pos,proj=[w[k].float().cuda() for k in ('token_embedding.weight','positional_embedding','text_projection')]
    def encode(noun):
        ref=t.tensor([[49406,320,noun,539,320,int(k),269,49407] for k in ids],device='cuda')
        out=[]
        for chunk in ref.split(128):
            z=enc((token[chunk]+pos[:8]).transpose(0,1)).transpose(0,1)
            out.append(normalize(ln(z)[:,7]@proj))
        return t.cat(out)
    return encode(3610),encode(1125)


def boundary(x,y):
    same=(x*y).sum(1,keepdim=True)
    margin=[]
    base=[]
    test=[]
    for i in range(0,len(x),768):
        sl=slice(i,i+768)
        delta=same[sl]-x[sl]@y.T
        dist2=2*(1-y[sl]@y.T)
        pos=t.arange(len(delta),device=x.device)
        delta[pos,i+pos]=t.inf
        dist2[pos,i+pos]=t.inf
        assert dist2.min()>1e-9
        dist=dist2.sqrt()
        dist[pos,i+pos]=1
        val,j=(delta/dist).min(1)
        normal=normalize(y[sl]-y[j])
        test.append(((x[sl]*normal).sum(1)-val).abs().max())
        dist[pos,i+pos]=t.inf
        base.append(dist.min(1).values/2)
        margin.append(val)
    err=float(t.stack(test).max())
    assert err<1e-10
    return t.cat(margin),t.cat(base),err


@t.inference_mode()
def main():
    bank=verified(('t_ce.npy','ce_language'))
    ids=words()
    D,P=prompts(ids)
    raw=t.tensor(np.load('t_ce.npy'),device='cuda')
    replay=float((D-raw).abs().max())
    assert replay<1e-4
    D=normalize(raw.double())
    X=normalize(P.double())
    a,b,e=boundary(X,D)
    c,d,f=boundary(D,X)
    r=a/b
    s=c/d
    w=t.minimum(r,s).clamp(0,1)
    rng=np.random.default_rng(42)
    vals=dict(test=w,pd=r,dp=s,absolute=t.minimum(a,c),cos=(X*D).sum(1),inside=t.minimum(b,d),
              same=(w>0).double(),random=w[rng.permutation(len(w))])
    q=t.tensor([0.,.01,.05,.25,.50,.75,.95,.99,1.],device=w.device,dtype=w.dtype)
    z=dict(bank=bank,checkpoint=C['checkpoint'],tokens=IDSHA,replay=replay,err=[e,f],fractions=q.tolist(),
           zeros=int((w==0).sum()),ones=int((w==1).sum()),pd_wrong=int((r<=0).sum()),dp_wrong=int((s<=0).sum()),
           quantiles={k:t.quantile(v,q).tolist() for k,v in vals.items()})
    assert all(v.isfinite().all() for v in vals.values())
    p=Path('template_retention.npz')
    np.savez(p,P=P.cpu().numpy(),**{k:v.cpu().numpy() for k,v in vals.items()})
    z['sha']=hashlib.sha256(p.read_bytes()).hexdigest()
    print(z['zeros'],z['ones'],z['quantiles']['test'],z['sha'])
    z.update(device=t.cuda.get_device_name(),peak=t.cuda.max_memory_allocated())
    save('template_retention_bank','text',z)
    print('DONE')


if __name__=='__main__':
    init()
    main()
