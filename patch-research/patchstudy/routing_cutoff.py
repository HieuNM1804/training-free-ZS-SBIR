"""Use a single retrieval ordering for both measures and both patch-order audits."""
from direct_ablation import earlier
from direct_core import verified,labels,t,np,save,init
from gallery import paths
from tf_sbir import metrics
import time


def audit(x,H,L,Y):
    K=len(H)
    out=[]
    samples=[]
    limit=t.arange(1,K+1,device=x.device,dtype=t.float64)
    for i in range(0,len(x),48):
        v=x[i:i+48].reshape(-1,512)@H.T
        o=v.argsort(dim=1,descending=True,stable=True)
        y=Y[i:i+48].repeat_interleave(50)
        hit=L[o]==y[:,None]
        c=hit.cumsum(1,dtype=t.int32)
        term=hit*c/limit
        h=c[:,199]
        sub=term[:,:200].sum(1)/h.clamp_min(1)
        full=term.sum(1)/c[:,-1]
        a=t.stack([100*full,100*sub],1)
        out.append(a.reshape(-1,50,2))
        if i%480==0:
            r=t.empty_like(o[:50],dtype=t.float32)
            r.scatter_(1,o[:50],limit.float().expand_as(r))
            samples.append(((1-r/(K+1)).cpu(),y[:50].cpu(),a[:50].cpu()))
    scores,lab,ref=[t.cat(z) for z in zip(*samples)]
    kd={}
    for col,cap in enumerate((0,200)):
        batch=metrics.metric_batches(zip(scores,lab),L.cpu(),cap,100 if cap==0 else 200,8)
        err=float(abs(100*t.cat(list(batch))[:,0].double()-ref[:,col]).max())
        assert err<.001
        kd[str(cap)]=dict(n=len(ref),err=err)
    return t.cat(out),kd


def relation(ap,w,loc,k,ns):
    # For 49 use the same grid positions. For the 12 closest patches match cosine ranks.
    # Neither calculation uses agreement between drawings to change retrieval scores.
    a,b=t.triu_indices(k,k,1,device=ap.device)
    if k==12:
        index=w[:,2].argsort(dim=1,descending=True,stable=True)[:,:12]
        ap=ap.gather(1,index[:,:,None].expand(-1,-1,2))
        w=w.gather(2,index[:,None].expand(-1,3,-1))
    delta=ap[:,a]-ap[:,b]
    ok=delta.abs()>1.e-8
    keep=ok.all(2)
    use=keep[:-ns]&keep[-ns:][loc]
    paired=t.cat([use,use])
    def expand(v):
        return t.cat([v[:-ns],v[-ns:][loc]],0)
    ordinary,shared={},{}
    for c,cap in enumerate(('full','at200')):
        allow=ok[:,:,c]
        ordinary[cap+'_ties']=100*(1.-allow.double().mean(1))
        for i,read in enumerate(('fixed','native','cos')):
            key=cap+'_'+read
            vote=(w[:,i,a]-w[:,i,b]).sign()
            v=50*(1.+vote*delta[:,:,c].sign())
            ordinary[key]=(v*allow).sum(1)/allow.sum(1)
            shared[key]=(expand(v)*paired).sum(1)/paired.sum(1)
    shared['common_pair_count']=paired.sum(1).double()
    for stat in (ordinary,shared):
        for read in ('fixed','native','cos'):
            stat['change_'+read]=stat['at200_'+read]-stat['full_'+read]
        for cap in ('full','at200'):
            stat[cap+'_fixed_vs_native']=stat[cap+'_fixed']-stat[cap+'_native']
    return ordinary,shared


def report(table,loc,classes,ns,expanded=False):
    from direct_core import interval
    def freeze(v):
        a=v.cpu().numpy()
        if expanded:return a[:len(loc)],a[len(loc):]
        return a[:-ns],a[-ns:][loc]
    result={}
    for key,values in table.items():
        a,b=freeze(values)
        valid=np.isfinite(a)&np.isfinite(b)
        den=np.bincount(loc[valid],minlength=ns)
        keep=den>0
        def by(x):return np.bincount(loc[valid],weights=x[valid],minlength=ns)[keep]/den[keep]
        x,y=by(a),by(b)
        result[key]=dict(n=int(keep.sum()),sketches=int(valid.sum()),sketch=float(x.mean()),photo=float(y.mean()),
               delta=interval(x-y,classes[keep]))
    return result


@t.inference_mode()
def run(j):
    start=time.monotonic()
    names,g,gl,q,y=paths('sketchy_'+j)
    files={'routing_sketch'+j+'.npz':'routing_encode','routing_source'+j+'.npz':'routing_encode',
           'photo'+j+'.npy':'gallery_fp','ce_tokens'+j+'.npy':'ce_tokens'}
    sha={k:verified((k,v)) for k,v in files.items()}
    prev=earlier(j,sha,'routing_grade')
    assert all(sha[k]==prev['inputs'][k] for k in files)
    sk,src=(np.load(k) for k in list(files)[:2])
    pool=np.array([i for i,p in enumerate(g) if not p.stem.startswith('ext_')])
    keys={(v.parent.name,v.stem.rsplit('-',1)[0]) for v in q}
    which=np.array([i for i,a in enumerate(pool) if (g[a].parent.name,g[a].stem) in keys])
    source=pool[which]
    ids={(g[a].parent.name,g[a].stem):i for i,a in enumerate(source)}
    loc=np.array([ids[(v.parent.name,v.stem.rsplit('-',1)[0])] for v in q])
    ns=len(source)
    classes=gl.numpy()[source]
    assert ns==len(names)*100 and np.array_equal(classes[loc],y.numpy())
    h=t.tensor(np.load('photo'+j+'.npy').T.copy(),device='cuda')
    p,w=[t.tensor(np.concatenate([sk[k],src[k][which]]),device=h.device) for k in ('p','w')]
    fp=t.cat([t.tensor(np.load('ce_tokens'+j+'.npy',mmap_mode='c')[:,0],device=h.device),h[source]])
    _,_,Y,pi=labels(j)
    mask=t.tensor([i.stem.startswith('ext_') for i in g],device=h.device)
    ext=pi[mask[pi]]
    G=gl.cuda()[ext]
    T=t.cat([Y,gl.cuda()[source]])
    v=t.cat([fp[:,None],p],1)
    print(j,'same images',v.shape,len(ext),flush=True)
    ap,kd=audit(v,h[ext],G,T)
    base={'full_fp':ap[:,0,0],'at200_fp':ap[:,0,1]}
    for col,k in enumerate(('full','at200')):
        base[k+'_best_minus_fp']=ap[:,1:,col].amax(1)-ap[:,0,col]
    basic=report(base,loc,classes,ns)
    result={}
    for size in (49,12):
        one,both=relation(ap[:,1:],w,t.as_tensor(loc,device=h.device),size,ns)
        a=report(one,loc,classes,ns)
        b=report(both,loc,classes,ns,True)
        tag='full' if j=='1' else 'at200'
        for method in ('fixed','native','cos'):
            old=prev['extension_diagnostic']['paired']['all'][method+'_'+str(size)]
            new=a[tag+'_'+method]
            assert abs(old['delta'][0]-new['delta'][0])<1.e-6,(old,new)
        result[str(size)]=dict(natural=a,common=b)
        print(j,size,{m:{k:round(e[k]['delta'][0],3) for k in
              ('full_fixed','at200_fixed','full_native','at200_native','change_fixed')} for m,e in result[str(size)].items()},flush=True)
    save('routing_cutoff',j,dict(inputs=sha,kd=kd,extension_only=True,reference=basic,results=result,
         seed=42,seconds=time.monotonic()-start,device=t.cuda.get_device_name(),workers=8,peak=t.cuda.max_memory_allocated()))


if __name__=='__main__':
    init()
    for j in '12':run(j)
    print('DONE')
