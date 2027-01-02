"""Choose a word by agreement of the remaining lexical context. Inference uses one sketch."""
from oracle_text_scores import Path,time,json,hashlib,t,np,load_inputs,post,checksum,measure,init,save
import oracle_text_report as ref
from oracle_text_report import bootstrap,Readouts,load,Images,paths,encode
from patch_word_pairs import inputs
from patch_word_removal import tags
from fp_word_coverage import scores


def choose(x,q,T,validate=False):
    z=post(t.cat([x,q[:,None]],1),T)
    P=z[:,1:50]
    Q=z[:,50]
    ids=z[:,0].argsort(dim=1,descending=True,stable=True)[:,:64]
    V=P.gather(2,ids[:,None,:].expand(len(x),49,64))
    where=V.argmax(1)
    affinity=(P.sqrt()*Q[:,None].sqrt()).sum(2)
    prior=Q.gather(1,ids)
    def context(loc):
        raw=affinity.gather(1,loc)
        weight=V.gather(1,loc[:,None]).squeeze(1)
        return (raw-(weight*prior).sqrt())/((1-weight)*(1-prior)).sqrt()
    held=context(where)
    keep=affinity.gather(1,where)
    shuffled=context(where[:,np.random.default_rng(42).permutation(64)])
    if validate:
        for i in range(min(len(x),2)):
            a=Q[i].repeat(64,1)
            b=P[i,where[i]].clone()
            for value in (a,b):
                value.scatter_(1,ids[i,:,None],0.)
                value/=value.sum(1,keepdim=True)
            assert float(((a.sqrt()*b.sqrt()).sum(1)-held[i]).abs().max())<1.e-10
    out=dict(context=held,keep=keep,shuffle=shuffled)
    win=lambda s:ids.gather(1,s.argmax(1,keepdim=True)).squeeze(1)
    return dict(fp_top=ids[:,0],**{k:win(v) for k,v in out.items()}),ids,out


def pixels(j,x,q,b,T,picks):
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
        _,(_,_,B,_)=read(g,k)
        vals=choose(feat,Q,T)[0]
        for name,u in vals.items():
            assert u.tolist()==picks[name][i].tolist(),(name,u.tolist(),picks[name][i].tolist())
        return post(B,T).T[t.stack(list(vals.values()),1)]
    n=8
    iq=np.linspace(0,len(x)-1,n,dtype=int).tolist()
    ig=((np.linspace(0,len(g)-1,n,dtype=int)+9)%len(g)).tolist()
    raw=post(b,T).T[np.stack([v[iq] for v in picks.values()],1)]
    high=raw.argmax(2).flatten().tolist()
    m=len(high)
    a=t.stack([calc([i],[k])[0,:,0] for i,k in zip(iq,ig)])
    z=calc(iq,ig)
    u=calc(iq[::-1]+iq[:2],high+ig+ig[::-1])
    d=calc(iq,high+ig)
    e=calc(iq[::-1]+iq,ig)
    err=max(float(s.abs().max()) for s in [a-z.diagonal(dim1=0,dim2=2).T,
        z-raw[:,:,ig],z-u[:n,:,m:m+n].flip(0),z-u[:n,:,m+n:].flip([0,2]),
        z[:2]-u[n:,:,m:m+n],z-d[:,:,m:],d-raw[:,:,high+ig],z-e[n:],z-e[:n].flip(0)])
    assert err<2.e-4
    return dict(max_abs=err,tol=2.e-4,identical_ids=True,n=n,
       higher=(raw.amax(2)>raw[:,:,ig].diagonal(dim1=0,dim2=2).T).sum(0).tolist())


def score_table(j,b,T,pi,gl,y,picks):
    P=post(b,T)[pi].T.contiguous()
    L=t.tensor(gl[pi],device=T.device)
    Y=t.tensor(y,device=T.device)
    ranks={}
    truth={}
    out={}
    for key,word in picks.items():
        all_v=[]
        rank=t.empty((len(y),len(gl)),dtype=t.float32)
        for i in range(0,len(y),512):
            sl=slice(i,i+512)
            s=P[word[sl]]
            a,o=measure(j,s,L,Y[sl])
            all_v.append(a.cpu())
            rr=t.empty_like(o,dtype=t.float32)
            rr.scatter_(1,o,t.arange(1,len(gl)+1,device=T.device,dtype=t.float32).expand_as(o))
            rank[sl]=(1-rr/(len(gl)+1)).cpu()
        out[key]=t.cat(all_v).numpy()
        truth[key]=t.from_numpy(out[key][:,:2])
        ranks[key]=rank
    print(j,'mAP',{k:round(v[:,0].mean(),4) for k,v in out.items()},flush=True)
    ref._task=(ranks,truth,L.cpu(),Y.cpu(),j)
    try:
        with ref.mp.get_context('fork').Pool(processes=len(ranks)) as pool:
            kd=dict(zip(ranks,pool.map(ref.official,list(ranks))))
    finally:
        ref._task=None
    print(j,'KD',len(y),max(z['max_abs'] for z in kd.values()),flush=True)
    return out,kd


def adjacent(rows,ids,y,tag,stats,exclude):
    a=rows[:,y[:,None],ids,0]
    good=np.sign(a[:,:,::2]-a[:,:,1::2])
    mask=(good[0]!=0)&(good[0]==good[1])
    if exclude:
        valid=ids!=tag[:,None]
        mask&=(tag[:,None]>=0)&valid[:,::2]&valid[:,1::2]
    left,right=mask&(good[0]>0),mask&(good[0]<0)
    use=left.any(1)&right.any(1)
    ci=bootstrap(y[use])
    vals={}
    for k,v in stats.items():
        sign=np.sign(v[:,::2]-v[:,1::2])
        hit=50*(1+sign*good[0])
        def avg(m):return (m*hit).sum(1)[use]/m.sum(1)[use]
        vals[k]=.5*(avg(left)+avg(right))
    return dict(n=int(use.sum()),pairs=int(mask[use].sum()),accuracy={k:ci(v) for k,v in vals.items()},
        vs={k:ci(vals['context']-v) for k,v in vals.items() if k!='context'})


def report(res,y,mask,picks,ids):
    ci=bootstrap(y[mask])
    v={k:a[mask] for k,a in res.items()}
    pairs=[('context',k) for k in v if k!='context']+[('switch','p376')]
    return dict(n=int(mask.sum()),classes=len(np.unique(y[mask])),
        means={k:m.mean(0).tolist() for k,m in v.items()},
        diffs={u+'_minus_'+k:[ci(d) for d in (v[u]-v[k]).T] for u,k in pairs},
        hit_to_miss=int(((v['p376'][:,2]==0)&(v['context'][:,2]>0)).sum()),
        miss_to_hit=int(((v['p376'][:,2]>0)&(v['context'][:,2]==0)).sum()),
        same_as_top=ci(100.*(picks['context'][mask]==picks['fp_top'][mask])),
        rank=ci(1.+(ids[mask]==picks['context'][mask,None]).argmax(1)))


def run(j):
    t0=time.monotonic()
    x,h,q,b,T,pi,files,gl,y,sha,prev=load_inputs(j)
    z,meta=inputs(j)
    assert sha==meta['inputs'] and np.array_equal(z['y'],y)
    folds=[z['A'],z['B']]
    assert [hashlib.sha256(v.tobytes()).hexdigest() for v in folds]==meta['partition']['fold_sha']
    batches=[choose(u,v,T,i==0) for i,(u,v) in enumerate(zip(x.split(64),q.split(64)))]
    merge=lambda n:{k:t.cat([a[n][k] for a in batches]).cpu().numpy() for k in batches[0][n]}
    picks,stat=merge(0),merge(2)
    ids=t.cat([a[1] for a in batches]).cpu().numpy()
    assert np.array_equal(picks['fp_top'],z['top'][:,0])
    assert all(np.isfinite(a).all() for a in stat.values())
    audit=pixels(j,x,q,b,T,picks)
    print(j,'pixels',audit,flush=True)
    result,kd=score_table(j,b,T,pi,gl,y,picks)
    table=z['stats']
    assert np.max(abs(result['fp_top']-table[:,0,2,0]))<.001
    result.update(fp=table[:,0,0,0],p376=table[:,0,1,50])
    result['switch']=np.where(result['context'][:,:1]>result['p376'][:,:1],
                              result['context'],result['p376'])
    fp=result['fp'][:,0]<50
    low=result['p376'][:,0]<50
    groups=dict(all=np.ones(len(y),bool),both_low=fp&low,only_fp_low=fp&~low,only_q_low=~fp&low)
    reports={k:report(result,y,m,picks,ids) for k,m in groups.items()}
    rows,sample=scores(j,b,T,gl,folds,int(max(gl))+1)
    tag,dh=tags(j,y)
    comparisons={str(flag):adjacent(rows,ids,y,tag,stat,flag) for flag in (False,True)}
    save('fp_word_context',j,dict(device=t.cuda.get_device_name(),torch=str(t.__version__),
        seed=42,cache=meta['cache'],inputs=sha,partition=meta['partition'],count=64,
        pixels=audit,kd=kd,kd_samples=sample,report=reports,adjacent=comparisons,label_hash_eval=dh,
        code=checksum(Path(__file__)),workers=len(picks),sample_workers=8,seconds=time.monotonic()-t0,
        metrics=['AP','P','miss200','first_rank','hits200'],peak=t.cuda.max_memory_allocated(),
        labels='used only for evaluation, adjacent comparisons and the upper bound named switch',
        tie='FP rank then dictionary order; first patch',exclude='True removes exact token in diagnostic'))


if __name__=='__main__':
    init()
    with t.inference_mode():
        for j in '12':run(j)
    print('DONE',flush=True)
