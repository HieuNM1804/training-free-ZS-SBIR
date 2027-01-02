"""Evaluation-only name exclusion and matched donors. Never a retrieval algorithm."""
from oracle_text_scores import Path,time,json,hashlib,t,np,load_inputs,post,checksum,measure,init,save
from oracle_text_report import bootstrap,pixels
from patch_word_pairs import inputs
from patch_word_removal import tags
from patch_text_factor import replay


def scores(j,b,T,gl,folds,nclasses):
    B=post(b,T)
    data=[]
    kd=[]
    for ix in folds:
        S=B[ix].T.contiguous()
        L=t.tensor(gl[ix],device=T.device)
        samples=[]
        parts=[]
        # A single score vector per dictionary word. Use class labels only after ranking.
        for i in range(0,len(T),1024):
            s=S[i:i+1024]
            order=s.argsort(dim=1,descending=True,stable=True)
            lab=L[order]
            z=[]
            for k in range(nclasses):
                hit=lab==k
                c=hit.cumsum(1,dtype=t.int32)
                n=len(L) if j=='1' else 200
                cutoff=100 if j=='1' else 200
                div=t.arange(1,n+1,device=T.device,dtype=t.double)
                ap=(hit[:,:n]*c[:,:n]/div).sum(1)/c[:,n-1].clamp_min(1)
                v=t.stack((ap*100,c[:,cutoff-1].double()*(100/cutoff),
                           100*(c[:,199]==0),(c==0).sum(1)+1,c[:,199]),1)
                z.append(v)
                if not i%4096:
                    r=order[:8]
                    rr=t.empty_like(r,dtype=t.float32)
                    rr.scatter_(1,r,t.arange(1,len(ix)+1,device=T.device,dtype=t.float32).expand_as(r))
                    samples.append(((1-rr/(len(ix)+1)).cpu(),t.full((len(r),),k),v[:len(r),:2].cpu()))
            parts.append(t.stack(z))
        data.append(t.cat(parts,1).cpu().numpy())
        kd.append(replay(samples,L,j))
        print(j,'photo half',len(ix),kd[-1],flush=True)
    return np.stack(data),kd


def proposals(x,q,T,y):
    batches=[]
    for sl in range(0,len(x),64):
        z=post(t.cat([x[sl:sl+64],q[sl:sl+64,None]],1),T)
        opts=[z[:,0],z[:,50],z[:,1:50].amax(1)]
        batches.append(t.stack([s.argsort(dim=1,descending=True,stable=True)[:,:65] for s in opts],1))
    fp,Q,local=t.cat(batches).cpu().numpy().transpose(1,0,2)
    rng=np.random.default_rng(42)
    same=np.empty(len(y),int)
    diff=np.empty(len(y),int)
    for c in np.unique(y):
        ids=rng.permutation(np.flatnonzero(y==c))
        same[ids]=np.roll(ids,1)
        diff[ids]=rng.choice(np.flatnonzero(y!=c),len(ids),replace=False)
    assert np.all(y[diff]!=y) and np.all(y[same]==y) and np.all(same!=np.arange(len(y)))
    random=np.stack([rng.choice(len(T),65,replace=False) for _ in y])
    return dict(fp=fp,q=Q,patch=local,same=fp[same],diff=fp[diff],random=random)


def select(data,y,lists,target,base):
    results={}
    rates={}
    row=np.arange(len(y))
    for key,v in lists.items():
        keep=(v!=target[:,None])
        ids=v[keep&(keep.cumsum(1)<=64)].reshape(len(y),64)
        assert not np.any(ids==target[:,None])
        best=0.
        optional=0.
        rank=0.
        rate=0.
        for i in (0,1):
            a=data[i,y[:,None],ids,0]
            m=a.argmax(1)
            rank=rank+.5*(m+1)
            val=data[1-i,y,ids[row,m]]
            best=best+.5*val
            use=a[row,m]>base[:,i,0]
            rate=rate+50.*use
            optional=optional+.5*np.where(use[:,None],val,base[:,1-i])
        results[key]=best
        results[key+'_keep']=optional
        rates[key+'_use']=rate
        rates[key+'_rank']=rank
    results['p376']=base.mean(1)
    return results,rates


def report(res,rates,y,mask):
    ci=bootstrap(y[mask])
    v={k:a[mask] for k,a in res.items()}
    comp=[('fp',k) for k in ['p376','diff','q','same','patch','random']]+[
          ('fp_keep','p376'),('fp_keep','fp'),('fp_keep','diff_keep'),('patch','q')]
    return dict(n=int(mask.sum()),classes=len(np.unique(y[mask])),
        means={k:m.mean(0).tolist() for k,m in v.items()},
        diffs={u+'_minus_'+k:[ci(d) for d in (v[u]-v[k]).T] for u,k in comp},
        selection={k:ci(a[mask]) for k,a in rates.items()})


def run(j):
    t0=time.monotonic()
    x,h,q,b,T,pi,files,gl,y,sha,prev=load_inputs(j)
    z,meta=inputs(j)
    assert sha==meta['inputs'] and np.array_equal(z['y'],y)
    folds=[z['A'],z['B']]
    assert [hashlib.sha256(v.tobytes()).hexdigest() for v in folds]==meta['partition']['fold_sha']
    audit=pixels(j,x,h,q,b,T)
    lists=proposals(x,q,T,y)
    assert np.array_equal(lists['fp'][:,0],z['top'][:,0]) and np.array_equal(lists['q'][:,0],z['top'][:,50])
    data,kd=scores(j,b,T,gl,folds,int(max(gl))+1)
    target,dh=tags(j,y)
    mapped=target>=0
    table=z['stats']
    base=table[:,1:,1,50]
    fp=table[:,0,0,0,0]<50
    low=table[:,0,1,50,0]<50
    groups=dict(mapped=mapped,both_low=mapped&fp&low,only_fp_low=mapped&fp&~low,only_q_low=mapped&~fp&low)
    reports={}
    for name,v in [('all_ids',np.full(len(y),-1)),('omit',target)]:
        res,rates=select(data,y,lists,v,base)
        masks=groups if name=='omit' else dict(all=np.ones(len(y),bool),**groups)
        reports[name]={k:report(res,rates,y,m) for k,m in masks.items()}
        print(j,name,{k:round(z[0],4) for k,z in reports[name]['mapped']['means'].items()},flush=True)
    path=Path('patch_name_weight_'+j+'.json')
    assert checksum(path) in Path('patch_name_weight.log').read_text()
    old=json.loads(path.read_text())['report']['all']['means']['alone']
    err=float(np.max(abs(np.array(old)-reports['all_ids']['all']['means']['fp_keep'])))
    assert err<1.e-6,err
    save('fp_word_coverage',j,dict(device=t.cuda.get_device_name(),torch=str(t.__version__),
        seed=42,cache=meta['cache'],inputs=sha,partition=meta['partition'],count=64,
        pixels=audit,kd_samples=kd,report=reports,ref=checksum(path),ref_error=err,label_hash_eval=dh,
        code=checksum(Path(__file__)),workers=8,seconds=time.monotonic()-t0,
        metrics=['AP','P','miss200','first_rank','hits200'],peak=t.cuda.max_memory_allocated(),
        labels='evaluation only; AP selection and donor groups use class labels',
        tie='keep Q then first nomination',omit='remove exact token and refill before selection',
        donors='same class excludes own query index; unrelated sketch drawn from other classes'))


if __name__=='__main__':
    init()
    with t.inference_mode():
        for j in '12':run(j)
    print('DONE',flush=True)
