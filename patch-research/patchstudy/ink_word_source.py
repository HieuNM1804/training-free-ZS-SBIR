"""Test whether inked positions contribute more to useful words after removal of the global direction."""
from stable_terms import *
from direct_core import verified
from direct_ablation import main
from write_encode import pieces,Images
from write_covariance import desc


def directions(raw,mask):
    f,x,z=desc(raw)
    m=mask.float()
    perm=t.tensor(np.random.default_rng(42).permutation(49),device=f.device)
    def total(v,a):
        return (v.mT@a[...,None]).squeeze(2)
    d=total(x,m)
    assert (d+total(x,1-m)).abs().max()<2.e-5
    assert (d*f).sum(1).abs().max()<2.e-5
    return dict(ink=d,fp=f,value=total(z,m),perm=total(x,m[:,perm]),reverse=total(x,m.flip(1)))


def verify(j,m,vec,ink,T):
    ds=paths('sketchy_'+j)[3]
    n=8
    def read(inds):
        files=Images([ds[k] for k in inds])
        raw=t.stack([files[k] for k in range(len(files))]).cuda()
        mask=raw.float().mean(-1).reshape(-1,7,32,7,32).amin((2,4)).reshape(-1,49)<128
        assert t.equal(mask,ink[inds])
        return t.stack(list(directions(pieces(m,raw),mask).values()),1).double()@T.T
    i=np.linspace(0,len(ds)-1,n,dtype=int).tolist()
    ref=t.stack([v[i] for v in vec.values()],1).double()@T.T
    a=t.cat([read([k]) for k in i])
    b=read(i[::-1]+i+i[:2])
    err=t.stack([x.abs().amax((0,2)) for x in [a-ref,b[:n].flip(0)-ref,b[n:n*2]-ref,b[n*2:]-ref[:2]]]).amax(0)
    assert err.max()<2.e-4,err
    return dict(n=n,max_abs=dict(zip(vec,err.tolist())),words=T.size(0),tol=2.e-4)


def compare(s,good,other,Y,left,right,sub):
    keys=list(s)
    a=good[:,left:right]
    b=other[:,left:right]&~a
    before=a[:,:-1]&b[:,1:]
    after=a[:,1:]&b[:,:-1]
    eligible=(before|after).any(1)&sub
    keep=before.any(1)&after.any(1)&sub
    results=dict(eligible=int(eligible.sum()),queries=int(keep.sum()),total=int(sub.sum()),
                 pairs=int((before[keep]|after[keep]).sum()),classes=int(Y[keep].unique().numel()))
    if not keep.any():return results
    cl=Y[keep].cpu().numpy()
    def accuracy(z):
        u=z[keep,left:right]
        w=50+50*(u[:,:-1]-u[:,1:]).sign()
        one=lambda a,b:(a*b).sum(1)/b.sum(1)
        return ((one(w,before[keep])+one(100-w,after[keep]))/2).cpu().numpy()
    scores={k:accuracy(s[k]) for k in keys}
    results['win']={k:interval(x,cl) for k,x in scores.items()}
    results['delta']={k:interval(scores['ink']-v,cl) for k,v in scores.items() if k!='ink'}
    return results


def run(j,m):
    start=time.monotonic()
    f,h,Q,B,T,V,sha=features(j)
    prior=earlier(j,sha,'stable_terms')
    writes=earlier(j,sha,'write_encode')['checked']['q']
    name='writes_q'+j+'.npy'
    sha[name]=verified((name,'write_encode'))
    assert sha[name]==writes['sha'] and writes['source']==sha['ce_tokens'+j+'.npy']
    key='fp_ink'+j+'.npy'
    sha[key]=verified((key,'fp_reflect_encode'))
    rec=earlier(j,sha,'fp_reflect_encode')
    assert rec['rgb']==writes['rgb'] and rec['mask']==sha[key]
    ink=t.as_tensor(np.load(key),device='cuda').bool()
    x=t.as_tensor(np.load(name,mmap_mode='c'),device='cuda')
    vec=directions((f,x[:,0],x[:,1]),ink)
    del x
    T=T.double()
    check=verify(j,m,vec,ink,T)
    words=prefix(Q,T)
    s={k:t.cat([(v.double()@T.T).gather(1,a) for v,a in zip(z.split(512),words.split(512))])
       for k,z in vec.items()}
    p=post(B.double(),T)
    scores=t.cat([post(x.double(),T)@p.T for x in Q.split(384)])
    print(j,'frozen scores',check,flush=True)
    names,L,Y,pi=labels(j)
    _,files,gl,_,_=paths('sketchy_'+j)
    folds,info=partition(j,files,gl.numpy(),pi)
    assert info==prior['partition']
    c=int(j)-1
    tables=[]
    kd=[]
    for sub in folds:
        v=p[sub].T
        gt=gl.cuda()[sub]
        order=t.cat([a.argsort(dim=1,descending=True,stable=True).int() for a in v.split(512)])
        u=all_ap(order,gt,len(names),c)
        kd.append(check_words(order,u,gt,c))
        tables.append(u[:,:,0].T.contiguous())
        del v,order
    ap=t.cat([measure(u[:,pi],L,y,False)[0] for u,y in zip(scores.split(384),Y.split(384))]).cuda()[:,c]
    assert abs(float(ap.mean())-earlier(j,sha,'write_covariance')['metrics']['p376'][0])<1.e-6
    useful=(tables[0]>=50)&(tables[1]>=50)
    good=useful[Y[:,None],words]
    other=useful.any(0)[words]&~good
    results={}
    for k,subset in [('all',ap>=0),('under50',ap<50)]:
        for lab,a,b in [('head',0,32),('tail',32,512)]:
            r=compare(s,good,other,Y,a,b,subset)
            results[k+'_'+lab]=r
            print(j,k,lab,r['queries'],r['pairs'],[round(v[0],2) for v in r.get('win',{}).values()],flush=True)
    save('ink_word_source',j,dict(seed=42,inputs=sha,check=check,partition=info,word_kd=kd,
        p376_mean=float(ap.mean()),diagnostic_only=results,bootstrap_by_class=10000,workers=10,
        seconds=time.monotonic()-start,device=t.cuda.get_device_name(),peak=t.cuda.max_memory_allocated()))


if __name__=='__main__':main(run)
