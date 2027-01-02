"""Match two distinct shared words at one patch of one sketch using all native terms."""
import oracle_text_report as ref
from oracle_text_scores import Path,time,json,hashlib,t,np,load_inputs,post,checksum,measure,init,save
from oracle_text_report import bootstrap,Readouts,load,Images,paths,encode
from patch_word_groups import maps,move

NAMES=('fp','p376','no_location','same','shuffle','repeat')


def score(x,q,h,B,B2,T,perm):
    Q=post(q,T)
    C=post(x[:,1:],T)
    R=C/C.sum(1,keepdim=True)
    U=R*Q[:,None]
    def moment(u):
        # Sum over locations, with and without repeated word IDs.
        a=u.flatten(0,1)@B.T
        return a.view(len(x),49,len(B)).square().sum(1)
    full=moment(U)
    diag=U.square().sum(1)@B2.T
    s=Q@B.T
    # Permuting locations for each word does not change the diagonal.
    return dict(fp=x[:,0]@h.T,p376=s,no_location=s.square()-Q.square()@B2.T,
                same=full-diag,shuffle=moment(move(U,perm))-diag,repeat=full)


def validate(device):
    # Compare to an explicit ordered-double-sum on a small vocabulary.
    rng=np.random.default_rng(42)
    arr=lambda n:t.tensor(rng.normal(size=(n,512)),device=device,dtype=t.double)
    norm=lambda a:t.nn.functional.normalize(a,dim=-1)
    T=norm(arr(37))
    x=norm(arr(3*50)).view(3,50,-1)
    q,h=norm(arr(3)),norm(arr(4))
    B=post(norm(arr(4)),T)
    perm=maps(len(T),device)[0]['words']
    out=score(x,q,h,B,B.square(),T,perm)
    C=post(x[:,1:],T)
    R=C/C.sum(1,keepdim=True)
    z=post(q,T)[:,None]*B
    prod=z[:,:,:,None]*z[:,:,None,:]
    cross=prod*(1-t.eye(len(T),device=device))
    kernel=R.transpose(1,2)@R
    Rs=move(R,perm)
    cm=lambda a,k:(a*k[:,None]).sum((-1,-2))
    checks=dict(p376=z.sum(-1),no_location=cross.sum((-1,-2)),same=cm(cross,kernel),
                shuffle=cm(cross,Rs.transpose(1,2)@Rs),repeat=cm(prod,kernel))
    err=max(float((out[k]-v).abs().max()) for k,v in checks.items())
    assert err<1.e-12
    return err


def pixels(j,x,h,q,b,T,perm):
    model=Readouts(load())
    _,g,_,qs,_=paths('sketchy_'+j)
    def read(ds,i):
        a=Images([ds[k] for k in i])
        z=t.stack([a[k] for k in range(len(i))]).cuda()
        e=encode(model.v,(z.permute(0,3,1,2).contiguous().float()/255-model.mu)/model.sd)
        return z,e
    def calc(i,k):
        z,(F,Q,_,_)=read(qs,i)
        _,v=model.read(model.stem(z))
        feat=t.cat([F[:,None],model.message(v)],1)
        _,(H,_,B,_)=read(g,k)
        p=post(B,T)
        return t.stack(list(score(feat,Q,H,p,p.square(),T,perm).values()),1)
    n=8
    iq=np.linspace(0,len(x)-1,n,dtype=int).tolist()
    ig=((np.linspace(0,len(g)-1,n,dtype=int)+9)%len(g)).tolist()
    p=post(b,T)
    raw=t.stack(list(score(x[iq],q[iq],h,p,p.square(),T,perm).values()),1)
    high=raw.argmax(2).flatten().tolist()
    m=len(high)
    a=t.stack([calc([i],[k])[0,:,0] for i,k in zip(iq,ig)])
    z=calc(iq,ig)
    u=calc(iq[::-1]+iq[:2],high+ig+ig[::-1])
    d=calc(iq,high+ig)
    e=calc(iq[::-1]+iq,ig)
    tests=[(a,z.diagonal(dim1=0,dim2=2).T),(z,raw[:,:,ig]),(z,u[:n,:,m:m+n].flip(0)),
           (z,u[:n,:,m+n:].flip([0,2])),(z[:2],u[n:,:,m:m+n]),(z,d[:,:,m:]),
           (d,raw[:,:,high+ig]),(z,e[n:]),(z,e[:n].flip(0))]
    err=max(float((s-k).abs().max()) for s,k in tests)
    idx=NAMES.index('same')
    rel=max(float((s[:,idx]/k[:,idx]-1).abs().max()) for s,k in tests)
    print(j,'pixels',err,rel,flush=True)
    assert err<2.e-4 and rel<.001
    return dict(max_abs=err,tol=2.e-4,max_relative_same=rel,relative_tol=.001,n=n,
       higher=(raw.amax(2)>raw[:,:,ig].diagonal(dim1=0,dim2=2).T).sum(0).tolist())


def evaluate(j,x,q,h,b,T,pi,gl,y,perm):
    B=post(b,T)
    B2=B.square()
    idx=t.tensor(pi,device=T.device)
    Y=t.tensor(y,device=T.device)
    L=t.tensor(gl[pi],device=T.device)
    vals={k:[] for k in NAMES}
    ranks={k:t.empty((len(y),len(gl)),dtype=t.float32) for k in NAMES}
    t0=time.monotonic()
    minimum=[]
    for i in range(0,len(y),64):
        sl=slice(i,i+64)
        out=score(x[sl],q[sl],h,B,B2,T,perm)
        minimum.append(t.stack([v.amin().double() for v in out.values()]))
        for name,s in out.items():
            a,o=measure(j,s.index_select(1,idx),L,Y[sl])
            vals[name].append(a)
            rr=t.empty_like(o,dtype=t.float32)
            rr.scatter_(1,o,t.arange(1,len(gl)+1,device=T.device,dtype=t.float32).expand_as(o))
            ranks[name][sl]=(1-rr/(len(gl)+1)).cpu()
        if i%4096==0 or i+64>=len(y):
            print(j,min(i+64,len(y)),round(time.monotonic()-t0,1),flush=True)
    low=t.stack(minimum).amin(0).tolist()
    assert min(low[1:])>0
    vals={k:t.cat(v).cpu().numpy() for k,v in vals.items()}
    print(j,'mAP',{k:round(v[:,0].mean(),4) for k,v in vals.items()},flush=True)
    truth={k:t.from_numpy(v[:,:2]) for k,v in vals.items()}
    ref._task=(ranks,truth,L.cpu(),Y.cpu(),j)
    try:
        with ref.mp.get_context('fork').Pool(processes=len(ranks)) as pool:
            kd=dict(zip(ranks,pool.map(ref.official,list(ranks))))
    finally:
        ref._task=None
    print(j,'KD',len(y),max(z['max_abs'] for z in kd.values()),flush=True)
    return vals,kd,dict(zip(NAMES,low))


def summary(a,y,mask):
    ci=bootstrap(y[mask])
    vals={k:v[mask] for k,v in a.items()}
    def diff(u,v):return [ci(z) for z in (vals[u]-vals[v]).T]
    pairs=[('same',k) for k in NAMES if k!='same']+[
        ('no_location','p376'),('switch_q','p376'),('switch_no_location','no_location')]
    return dict(n=int(mask.sum()),classes=len(np.unique(y[mask])),
       means={k:v.mean(0).tolist() for k,v in vals.items()},
       paired={u+'_minus_'+v:diff(u,v) for u,v in pairs},
       missed_to_hit=int(((vals['p376'][:,2]>0)&(vals['same'][:,2]==0)).sum()),
       hit_to_missed=int(((vals['p376'][:,2]==0)&(vals['same'][:,2]>0)).sum()))


def run(j):
    start=time.monotonic()
    x,h,q,b,T,pi,files,gl,y,sha,prev=load_inputs(j)
    ctrl,hashes=maps(len(T),T.device)
    perm=ctrl['words']
    err=validate(T.device)
    audit=pixels(j,x,h,q,b,T,perm)
    results,kd,low=evaluate(j,x,q,h,b,T,pi,gl,y,perm)
    for key in ('fp','p376'):
        assert abs(results[key].mean(0)-prev['metrics'][key]).max()<.001
    for base,label in [('p376','q'),('no_location','no_location')]:
        results['switch_'+label]=np.where(results['same'][:,:1]>results[base][:,:1],
                                           results['same'],results[base])
    fp=results['fp'][:,0]<50
    p=results['p376'][:,0]<50
    groups=dict(full=np.ones(len(y),bool),both_low=fp&p,only_fp_low=fp&~p,only_q_low=~fp&p)
    report={k:summary(results,y,mask) for k,mask in groups.items()}
    save('patch_word_location',j,dict(inputs=sha,device=t.cuda.get_device_name(),
        torch=str(t.__version__),seed=42,workers=len(NAMES),batch=64,
        code=checksum(Path(__file__)),perm_sha=hashes['words'],double_sum_error=err,
        pixels=audit,kd=kd,report=report,minimum=low,metrics=['AP','P','miss200','first_rank','hits200'],
        switches='label-informed bounds, never used to rank',beta=90,terms=len(T),
        seconds=time.monotonic()-start,peak=t.cuda.max_memory_allocated()))


if __name__=='__main__':
    init()
    with t.inference_mode():
        for j in '12':run(j)
    print('DONE',flush=True)
