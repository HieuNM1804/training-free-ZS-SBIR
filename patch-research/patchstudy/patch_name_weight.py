"""Post-hoc contribution of the patch magnitude after fixing FP nominations."""
from oracle_text_scores import Path,time,json,hashlib,t,np,load_inputs,post,checksum,measure,init,save
from oracle_text_report import bootstrap
from patch_word_pairs import inputs
from patch_text_factor import replay
from patch_name_budget import pixels

KEYS=['patch','fp','promote','shuffle','alone']


def estimate(j,x,q,b,T,indices,gl,y):
    orders=[t.tensor(v,device=T.device) for v in indices]
    labels=[t.tensor(gl[v],device=T.device) for v in indices]
    Y=t.tensor(y,device=T.device)
    B=post(b,T)
    parts=[]
    checks=[[] for _ in orders]
    err=[]
    rng=np.random.default_rng(42)
    perm=t.tensor(rng.permutation(64),device=T.device)
    t0=time.monotonic()
    for i in range(0,len(x),32):
        sl=slice(i,i+32)
        z=post(t.cat([x[sl],q[sl,None]],1),T)
        F=z[:,0]
        Q=z[:,50]
        ids=F.argsort(dim=1,descending=True,stable=True)[:,:64]
        w=z[:,1:50].amax(1).gather(1,ids)
        weights=[w,F.gather(1,ids),Q.amax(1,keepdim=True).expand_as(w),w[:,perm],None]
        n=len(Q)
        v=B.T.index_select(0,ids.flatten()).view(n,64,-1)
        qscore=Q@B.T
        Ybatch=Y[sl].repeat_interleave(65)
        block=[]
        for m,weight in enumerate(weights):
            if weight is None:
                s=v
            else:
                s=qscore[:,None,:]+(weight-Q.gather(1,ids))[:,:,None]*v
                if not i%2048:
                    fix=Q[0].repeat(64,1)
                    fix.scatter_(1,ids[0,:,None],weight[0,:,None])
                    err.append(float((fix@B.T-s[0]).abs().max()))
            all_scores=t.cat([qscore[:,None,:],s],1).flatten(0,1)
            out=[]
            for l,(idx,L) in enumerate(zip(orders,labels)):
                val,o=measure(j,all_scores.index_select(1,idx),L,Ybatch)
                out.append(val.view(n,65,5))
                if not i%2048:
                    r=o[:65]
                    rr=t.empty_like(r,dtype=t.float32)
                    rr.scatter_(1,r,t.arange(1,len(idx)+1,device=T.device,dtype=t.float32).expand_as(r))
                    checks[l].append(((1-rr/(len(idx)+1)).cpu(),Ybatch[:65].cpu(),val[:65,:2].cpu()))
            block.append(t.stack(out,1))
            del s,all_scores,o
        parts.append(t.stack(block,1))
        if not i%4096 or i+32>=len(x):
            t.cuda.synchronize()
            print(j,min(i+32,len(x)),round(time.monotonic()-t0,1),flush=True)
    assert max(err)<1.e-11
    a=t.cat(parts).cpu().numpy()
    assert a.shape==(len(y),5,2,65,5) and np.isfinite(a).all()
    kd=[replay(s,L,j) for s,L in zip(checks,labels)]
    return a,dict(kd=kd,max_direct_error=max(err))


def select(a):
    r=np.arange(len(a))
    opts={}
    same={}
    for i in range(2):
        ids=a[:,:,i,:,0].argmax(2)
        for m,k in enumerate(KEYS):
            for d,name in enumerate(KEYS):
                if m!=d and m*d!=0:continue
                key=name if m==d else name+'_at_'+k
                val=a[r,d,1-i,ids[:,m]]
                opts[key]=opts.get(key,0)+.5*val
            same[k]=same.get(k,0)+50.*(ids[:,m]==ids[:,0])
    opts['q']=a[:,0,:,0].mean(1)
    return opts,same


def summary(opts,same,y,mask):
    ci=bootstrap(y[mask])
    v={k:z[mask] for k,z in opts.items()}
    d={k:[ci(c) for c in (v['patch']-w).T] for k,w in v.items() if k!='patch'}
    rev={k:ci((v['patch_at_'+k]-v[k])[:,0]) for k in KEYS[1:]}
    return dict(n=int(mask.sum()),classes=len(np.unique(y[mask])),
       means={k:w.mean(0).tolist() for k,w in v.items()},patch_minus=d,
       patch_at_other_minus_other=rev,same_pct={k:ci(z[mask]) for k,z in same.items()})


def run(j):
    t0=time.monotonic()
    x,h,q,b,T,pi,files,gl,y,sha,prev=load_inputs(j)
    z,meta=inputs(j)
    assert sha==meta['inputs'] and np.array_equal(z['y'],y)
    folds=[z['A'],z['B']]
    assert [hashlib.sha256(v.tobytes()).hexdigest() for v in folds]==meta['partition']['fold_sha']
    audit=pixels(j,x,q,b,T)
    a,checks=estimate(j,x,q,b,T,folds,gl,y)
    opt,same=select(a)
    old=z['stats']
    assert abs(a[:,0,:,0]-old[:,1:,1,50]).mean(0).max()<.001
    fp=old[:,0,0,0,0]<50
    p=old[:,0,1,50,0]<50
    groups=dict(all=np.ones(len(y),bool),both_low=fp&p,only_fp_low=fp&~p,only_q_low=~fp&p)
    report={k:summary(opt,same,y,v) for k,v in groups.items()}
    base=Path('patch_name_budget_'+j+'.json')
    assert checksum(base) in Path('patch_name_budget.log').read_text()
    gold=json.loads(base.read_text())['report']['held']['all']['means']['fp_64']
    assert np.max(abs(np.array(report['all']['means']['patch'])-gold))<1.e-6
    print(j,'held',{k:round(v[0],4) for k,v in report['all']['means'].items()},flush=True)
    save('patch_name_weight',j,dict(device=t.cuda.get_device_name(),torch=str(t.__version__),
        seed=42,cache=meta['cache'],inputs=sha,partition=meta['partition'],batch=32,count=64,
        pixels_patch_top1=audit,checks=checks,report=report,ref=checksum(base),
        code=checksum(Path(__file__)),workers=8,seconds=time.monotonic()-t0,
        metrics=['AP','P','miss200','first_rank','hits200'],peak=t.cuda.max_memory_allocated(),
        labels='evaluation only; every choice including fallback uses the labels of the opposite half',
        tie='keep Q, then first FP nomination',swap='A_at_B uses the choice from B, including fallback'))


if __name__=='__main__':
    init()
    with t.inference_mode():
        for j in '12':run(j)
    print('DONE',flush=True)
