"""Compare the independent FP and P376 vocabularies on disjoint photo halves, evaluator only."""
from patch_transfer import digest,ThreadPoolExecutor,hashlib
from direct_core import t,np,features,post,labels,interval,save,init,paths
from direct_ablation import earlier
from word_lottery import all_ap,check_words
from error_triad import tags
from ranking_depth import measure
import time


def partition(j,files,gl,pi):
    ext=pi.cpu().tolist()
    rng=np.random.default_rng(42)
    with ThreadPoolExecutor(max_workers=10) as pool:
        hashes=list(pool.map(digest,[files[i] for i in ext]))
    groups={}
    for i,h in zip(ext,hashes):
        groups.setdefault(h,[]).append(i)
    count=np.zeros((2,int(gl.max())+1),dtype=int)
    fold={}
    # Cross-class exact pixel duplicates, if any, remain in one fold.
    values=list(groups.values())
    for ix in rng.permutation(len(values)):
        ids=values[ix]
        c=int(gl[ids[0]])
        f=int(count[0,c]>count[1,c]) if count[0,c]!=count[1,c] else int(rng.integers(2))
        for k in ids:
            fold[k]=f
            count[f,int(gl[k])]+=1
    assert len(fold)==len(ext) and count.min()>0
    p=[[i for i in ext if fold[i]==f] for f in (0,1)]
    assert not set(p[0]).intersection(p[1])
    info=dict(n_all=len(ext),pixel_groups=len(groups),sizes=[len(z) for z in p],
        min_class=count.min(1).tolist(),fold_sha=[hashlib.sha256(np.asarray(z,dtype='<i8').tobytes()).hexdigest() for z in p])
    return [t.tensor(z,device=pi.device) for z in p],info


def prefix(x,T):
    return t.cat([((90*z.double())@T.T).argsort(dim=1,descending=True,stable=True)[:,:512].contiguous() for z in x.split(384)])


def transfer(a,b):
    def one(u,v):
        z=u==u.amax(1,True)
        return ((z*v).sum(1)/z.sum(1))
    return (one(a,b)+one(b,a))/2


def select(a,b,w,ids):
    pair=t.arange(len(w),device=w.device)[:,None]
    v,z=a[pair,w],b[pair,w]
    good=(v>=50)&(z>=50)
    second=good&(ids[:,None]!=w)
    return dict(top32=good[:,:32].any(1),tail=good[:,32:].any(1),top512=good.any(1),
                top32_no_name=second[:,:32].any(1),tail_no_name=second[:,32:].any(1),
                top512_no_name=second.any(1),tail_count=second[:,32:].sum(1),
                transfer32=transfer(v[:,:32],z[:,:32]),transfer512=transfer(v,z),
                head1=(v[:,0]+z[:,0])/2)


def summary(data,mask,y):
    out=dict(n=int(mask.sum()),classes=len(np.unique(y[mask])),values={})
    if not mask.any():return out
    for k,z in data.items():
        x=z[mask]
        if x.dtype==bool:x=x*100.
        out['values'][k]=interval(x,y[mask])
    return out


@t.inference_mode()
def run(j):
    start=time.monotonic()
    f,h,Q,B,T,_,sha=features(j)
    prev=earlier(j,sha,'error_triad')
    T=T.double()
    p=post(B.double(),T)
    q=t.cat([post(z.double(),T) for z in Q.split(384)])
    s=q@p.T
    fp=f@h.T
    first=prefix(Q,T)
    other=prefix(f,T)
    del q
    print(j,'scores fixed',flush=True)
    names,L,Y,pi=labels(j)
    _,files,gl,_,_=paths('sketchy_'+j)
    folds,info=partition(j,files,gl.numpy(),pi)
    print(j,info,flush=True)
    tables=[]
    checks=[]
    col=int(j)-1
    for sub in folds:
        v=p[sub].T
        gt=gl.cuda()[sub]
        order=t.cat([a.argsort(dim=1,descending=True,stable=True).int() for a in v.split(512)])
        u=all_ap(order,gt,len(names),col)
        checks.append(check_words(order,u,gt,col))
        print(j,'verified',checks[-1],flush=True)
        tables.append(u[:,:,0].T.contiguous())
        del v,order
    del p
    def assess(x,key):
        pack=[measure(a[:,pi],L,b,False)[0] for a,b in zip(x.split(384),Y.split(384))]
        z=t.cat(pack).numpy()[:,[col,2+col,4,5,11]]
        assert abs(z.mean(0)-prev['metrics'][key]).max()<1e-6
        return z
    A=assess(fp,'fp')
    D=assess(s,'p376')
    ids,sha['evaluation_names']=tags(names,T.device)
    store={}
    for i in range(0,len(Y),256):
        sl=slice(i,i+256)
        a,b=[table[Y[sl]] for table in tables]
        v=select(a,b,first[sl],ids[Y[sl]])
        w=select(a,b,other[sl],ids[Y[sl]])
        d={k:z for k,z in v.items()}
        d.update({'fp_'+k:z for k,z in w.items()})
        d['fp_unique']=w['top512']&~v['top512']
        d['neither']=~(w['top512']|v['top512'])
        d['fp_unique_no_name']=w['top512_no_name']&~v['top512_no_name']
        d['gain_top512_vs_32']=v['transfer512']-v['transfer32']
        d['both_transfer']=select(a,b,t.cat([first[sl],other[sl]],1),ids[Y[sl]])['transfer512']
        d['gain_both_vs_512']=d['both_transfer']-v['transfer512']
        for k,z in d.items():store.setdefault(k,[]).append(z)
    data={k:t.cat(z).cpu().numpy() for k,z in store.items()}
    data.update(fp_ap=A[:,0],p376_ap=D[:,0])
    y=Y.cpu().numpy()
    lost=A[:,2]>0
    blank=D[:,2]>0
    masks=dict(all=np.ones(len(y),bool),fp_only=~lost&blank,p376_only=lost&~blank,both_miss=lost&blank,
               both_hit=~lost&~blank,both_under50=(A[:,0]<50)&(D[:,0]<50),p376_under50=D[:,0]<50)
    assert sum(int(v.sum()) for k,v in list(masks.items())[1:5])==len(y)
    results={k:summary(data,mask,y) for k,mask in masks.items()}
    for k,v in results.items():
        print(j,k,v['n'],{a:round(v['values'][a][0],2) for a in ('top32','top512','top512_no_name','fp_unique','transfer512','gain_both_vs_512')},flush=True)
    save('stable_terms',j,dict(diagnostic_only=results,inputs=sha,partition=info,word_kd=checks,bootstrap_by_class=10000,
        seed=42,workers=10,device=t.cuda.get_device_name(),seconds=time.monotonic()-start,peak=t.cuda.max_memory_allocated()))


if __name__=='__main__':
    init()
    for j in '12':run(j)
    print('DONE')
