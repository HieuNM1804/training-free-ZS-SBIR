"""Exact two-word comparison conditioned on a single photo. No teacher, top-k or gallery weights."""
from fp_reflect_encode import tokens,Readouts,load,paths,Images
from matched_grade import family,Interior,variants,cv2,visual
from direct_core import init,features,t,np,labels,interval,post,verified,save
from direct_verify import replay
from ranking_depth import measure
from fp_cross_check import balanced
from pathlib import Path
import json,time,hashlib

BASE=('fp_raw','fp_four','p376_raw','p376_four')
KEYS=('winner','loser','shuffled','self')
PERM=np.random.default_rng(42).permutation(49)


def relative(mass,affinity):
    # d_i = sum_j m_j sign(v_i-v_j). Each tie, including equal tokens, contributes zero.
    shape=affinity.shape
    a=affinity.reshape(-1,49)
    m=mass[:,None,:].expand(shape).reshape(-1,49)
    v,i=a.sort(dim=1,stable=True)
    u=m.gather(1,i)
    c=u.cumsum(1)
    d=c+c-u-1.
    # Exact ties are rare in active positions. Replace all such entries on tied rows.
    ties=(v[:,1:]==v[:,:-1]).any(1)
    rows=t.where(ties)[0]
    for ix in rows.split(8192):
        z=v[ix]
        d[ix]=((z[:,:,None]-z[:,None,:]).sign()*u[ix,None,:]).sum(2)
    return t.empty_like(d).scatter_(1,i,d).reshape(shape)


def adapt(x,q,h,p,T,check=False):
    # Draw a word w ~ q. a maps it to a sketch patch. m is the marginal of that patch.
    v=x[:,1:].double()
    a=(v@T.T).argmax(1)
    m=q.new_zeros(len(q),49).scatter_add_(1,a,q)
    assert (m.sum(1)-1).abs().max()<1.e-10
    b=q.new_zeros(len(q),49,len(T)).scatter_(1,a[:,None,:],q[:,None,:])
    # r[i,g] sums q[w]*p_g[w] over the words assigned to i.
    r=(b.flatten(0,1)@p.T).view(len(q),49,-1).transpose(1,2)
    del b
    base=r.sum(2)
    d=(v@h.T).transpose(1,2).contiguous()
    sel=relative(m,d)
    perm=t.as_tensor(PERM,device=T.device)
    null=relative(m,d[:,:,perm])
    own=relative(m,(v*x[:,:1].double()).sum(2)[:,None])
    corr=(sel*r).sum(2)
    out={'winner':base+corr,'loser':base-corr,
         'shuffled':base+(null*r).sum(2),'self':base+(own*r).sum(2)}
    if check:
        # Enumerate all 49x49 outcomes after conditioning on the two word assignments.
        ref=q@p.T
        assert ((base-ref).abs()/ref).max()<1.e-9
        for raw,key in [(d,'winner'),(d[:,:,perm],'shuffled'),
                        ((v*x[:,:1].double()).sum(2)[:,None],'self')]:
            sign=(raw[:2,:12,:,None]-raw[:2,:12,None,:]).sign()
            actual=(r[:2,:12,:,None]*m[:2,None,None,:]*(1+sign)).sum((2,3))
            assert ((out[key][:2,:12]-actual).abs()/ref[:2,:12]).max()<1.e-9
    return out


def verify(j,model,x,u,H,B,T,n=12):
    _,g,_,s,_=paths('sketchy_'+j)
    def calc(iq,ig):
        ds=Interior([s[k] for k in iq])
        raw,a,_=[t.stack(z).cuda() for z in zip(*(ds[i] for i in range(len(ds))))]
        v=variants(model.v,raw,a)
        h,_,b,_=visual(model.v,t.stack([Images(g)[k] for k in ig]).cuda())
        codes=adapt(tokens(model,raw),family(v,T)[1]['four'],h.double(),post(b.double(),T),T)
        return t.stack([codes[k] for k in KEYS],1)
    iq=np.linspace(0,len(x)-1,n,dtype=int).tolist()
    ig=((np.linspace(0,len(g)-1,n,dtype=int)+9)%len(g)).tolist()
    codes=adapt(x[iq],family(u[iq],T)[1]['four'],H.double(),post(B.double(),T),T,True)
    ref=t.stack([codes[k] for k in KEYS],1)
    high=ref.argmax(2).flatten().tolist()
    k=len(high)
    solo=t.stack([calc([i],[h])[0,:,0] for i,h in zip(iq,ig)])
    b=calc(iq,ig)
    c=calc(iq[::-1]+iq[:3],high+ig[::-1]+ig)
    d=calc(iq,high+ig)
    e=calc(iq[::-1]+iq,ig)
    errors=[solo-b.diagonal(dim1=0,dim2=2).T,b-ref[:,:,ig],b-c[:n,:,k:k+n].flip([0,2]),
            b-c[:n,:,k+n:].flip(0),b[:3]-c[n:,:,k+n:],b-d[:,:,k:],d-ref[:,:,high+ig],
            b-e[n:],b-e[:n].flip(0)]
    mx=t.stack([z.abs().amax(0) if z.ndim==2 else z.abs().amax((0,2)) for z in errors]).amax(0)
    assert float(mx.max())<2.e-4,mx
    y=t.arange(49,device=T.device,dtype=t.double)[None]
    m=(1+y)/(1+y).sum()
    v=(y%7).view(1,1,49)
    err=float((relative(m,v)-((v[:,:,:,None]-v[:,:,None,:]).sign()*m).sum(-1)).abs().max())
    assert err<1.e-12
    return dict(max_abs=dict(zip(KEYS,mx.tolist())),pairs=n,tol=2e-4,tie_abs=err,
                higher=(ref.amax(2)>ref[:,:,ig].diagonal(dim1=0,dim2=2).T).sum(0).tolist())


def freeze(j,model):
    _,H,_,B,T,V,sha=features(j)
    x=V.cuda()
    T=T.double()
    src='matched'+j+'.npy'
    sha[src]=verified((src,'matched_encode'))
    u=t.as_tensor(np.load(src),device=T.device)
    check=verify(j,model,x,u,H,B,T)
    print(j,'pixel',check,flush=True)
    P=post(B.double(),T)
    h=H.double()
    S={k:H.new_empty(len(x),len(H),dtype=t.float32 if k.startswith('fp_') else t.float64)
       for k in BASE+KEYS}
    err=0.
    for i in range(0,len(x),96):
        z=slice(i,i+96)
        f,q=family(u[z],T)
        for k in ('raw','four'):
            S['fp_'+k][z]=f[k]@H.T
            S['p376_'+k][z]=q[k]@P.T
        d=adapt(x[z],q['four'],h,P,T,i==0)
        for k in d:S[k][z]=d[k]
        ref=S['p376_four'][z]
        base=.5*(d['winner']+d['loser'])
        err=max(err,float(((ref-base).abs()/ref).max()))
        if (i+96)%2400==0:print(j,'fixed',i+96,round(time.monotonic()-CLOCK,2),flush=True)
    check['max_relative_identity']=err
    assert err<1.e-9 and all(v.min()>0 for k,v in S.items() if k in KEYS)
    print(j,'all scores frozen',err,flush=True)
    return S,sha,check


def adjacent(S,L,Y,pi):
    keys=('change','shuffle','self','change_minus_shuffle','fp_raw','fp_four')
    out={}
    for i in range(0,len(Y),256):
        z=slice(i,i+256)
        base=S['p376_four'][z][:,pi]
        order=base.argsort(dim=1,descending=True,stable=True)[:,:200]
        orig=pi[order]
        hit=L[order]==Y[z,None]
        def val(k):return S[k][z].gather(1,orig)
        q=val('p376_four')
        w,b,c=[val(k)/q for k in ('winner','shuffled','self')]
        values=t.stack([w,b,c,w-b,val('fp_raw'),val('fp_four')],2)
        delta=values[:,:-1]-values[:,1:]
        cross=hit[:,:-1]!=hit[:,1:]
        gap=(q[:,:-1]/q[:,1:]).log()
        assert gap.min()>=-1.e-9
        for key,which in [('near',cross&(gap<=.01)),('all',cross)]:
            groups=[]
            for first in (True,False):
                mask=which&(hit[:,:-1]==first)
                wins=50+50*delta.sign()*(1 if first else -1)
                groups.append(t.cat([mask.sum(1,keepdim=True),(wins*mask[:,:,None]).sum(1)],1))
            out.setdefault(key,[]).append(t.stack(groups,1).cpu().numpy())
    return {k:balanced(np.concatenate(v),Y.cpu().numpy(),keys) for k,v in out.items()}


@t.inference_mode()
def run(j,model):
    start=time.monotonic()
    S,sha,check=freeze(j,model)
    names,L,Y,pi=labels(j)
    col=int(j)-1
    label=Y.cpu().numpy()
    rows,ranks={},{}
    for k,v in S.items():
        parts=[measure(s[:,pi],L,z,True) for s,z in zip(v.split(384),Y.split(384))]
        rows[k],ranks[k]=[t.cat(r) for r in zip(*parts)]
    diag=adjacent(S,L,Y,pi)
    print(j,"adjacent",diag["near"]["values"],flush=True)
    del S,v
    maps={k:v[:,[col,col+2,4,5,11]].numpy() for k,v in rows.items()}
    means={k:v.mean(0).tolist() for k,v in maps.items()}
    print(j,'full',{k:round(v[0],4) for k,v in means.items()},flush=True)
    old='fp_complement_'+j+'.json'
    sha[old]=verified((old,'fp_complement'))
    prev=json.loads(Path(old).read_bytes())
    check['base_max']=max(float(abs(np.subtract(means[k],prev['metrics'][k])).max()) for k in BASE)
    assert check['base_max']<.001
    hard=np.maximum.reduce([maps[k][:,0] for k in BASE])<50
    assert hard.sum()==prev['groups']['common_four']['n']
    groups={}
    for tag,m in [('all',label>=0),('hard',hard)]:
        groups[tag]=dict(n=int(m.sum()),metrics={k:v[m].mean(0).tolist() for k,v in maps.items()},
            delta={k:[interval(d[m],label[m]) for d in (maps['winner']-maps[k]).T]
                   for k in BASE+KEYS[1:]})
    kd=replay(j,rows,ranks,L,Y)
    save('patch_conditioning',j,dict(metrics=means,groups=groups,kd=kd,check=check,
        adjacent=diag,perm=PERM.tolist(),inputs=sha,seconds=time.monotonic()-start,workers=len(rows),
        device=t.cuda.get_device_name(),peak=t.cuda.max_memory_allocated()))


if __name__=='__main__':
    CLOCK=time.monotonic()
    init()
    cv2.setNumThreads(1)
    model=Readouts(load())
    for j in '12':run(j,model)
    print('DONE')
