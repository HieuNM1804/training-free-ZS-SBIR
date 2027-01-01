"""Certified top terms by bounded-support photo mixtures. GPU screens, CPU refines."""
from witness_bounds import top,post,init,save,load_words,t,np
from concurrent.futures import ThreadPoolExecutor
from scipy.optimize import linprog
import time,warnings
from scipy.optimize import OptimizeWarning


def cpu_lp(w,R,P,k):
    # Variables are k times the photo mixture and the largest aggregate rival.
    n=P.shape[1]
    s=1000.
    A=np.empty((len(R),n+1))
    A[:,:n]=P[R]*s
    A[:,-1]=-1.
    cost=np.r_[-P[w].astype(float)*s,1.]
    sol=linprog(cost,A_ub=A,b_ub=np.zeros(len(R)),A_eq=np.r_[np.ones(n),0.][None],
        b_eq=[k],bounds=[(0.,1.)]*n+[(None,None)],method='highs-ds',options={
          'threads':1,'presolve':False,'primal_feasibility_tolerance':1e-8,
          'dual_feasibility_tolerance':1e-8})
    assert sol.success,sol.message
    x=np.clip(sol.x[:-1],0,1)
    dif=k-x.sum()
    if dif>0:x+=(1-x)*(dif/(n-x.sum()))
    else:x*=k/x.sum()
    b=np.maximum(-sol.ineqlin.marginals,0.)
    assert b.sum()>0 and np.max(x)<=1+1e-12 and abs(x.sum()-k)<1e-8
    return x/k,b/b.sum()


def screen(p,ids,k,reps,lo,hi,prior):
    # Fictitious play provides feasible mixtures. Never assume it converges.
    n,d=p.shape
    target=p[:,ids].T.contiguous()
    rows=t.arange(len(ids),device=p.device)
    opp=t.zeros((len(ids),n),device=p.device,dtype=p.dtype)
    photos=t.zeros_like(opp)
    saved=[]
    v=prior[ids]
    for i in range(1,reps+1):
        saved.append(v)
        opp.add_(p[:,v].T)
        delta=target-opp/i
        y,h=delta.topk(k,1)
        hi[ids]=t.minimum(hi[ids],y.mean(1))
        photos.scatter_add_(1,h,t.ones_like(y))
        W=photos@p
        own=W[rows,ids].clone()
        W[rows,ids]=-1.
        other,v=W.max(1)
        lo[ids]=t.maximum(lo[ids],(own-other)/(i*k))
    return t.stack(saved+[v],1)


def unsure(lo,hi,b=64,eps=1e-10):
    cert=lo.argsort(descending=True,stable=True)[:b]
    inside=t.zeros_like(lo,dtype=t.bool)
    inside[cert]=True
    outer=hi[~inside].max()
    cut=lo[cert[-1]]
    return ((~inside)&(hi>=cut-eps))|(inside&(lo<=outer+eps)),cert,cut,outer


def refine(p,ids,active,pool,pts,k,lo,hi):
    words=ids.tolist()
    jobs=[pool.submit(cpu_lp,w,sorted(active[w]),pts,k) for w in words]
    dual=t.zeros((len(ids),p.size(1)),device='cpu',dtype=t.float64)
    poses=[]
    for r,(w,job) in enumerate(zip(words,jobs)):
        a,b=job.result()
        poses.append(a)
        dual[r,sorted(active[w])]=t.from_numpy(b)
    resp=t.from_numpy(np.stack(poses)).cuda()@p
    rows=t.arange(len(ids),device=p.device)
    core=resp[rows,ids].clone()
    resp[rows,ids]=-1.
    opp,ix=resp.topk(6,1)
    low=core-opp[:,0]
    delta=p[:,ids].T-dual.cuda()@p.T
    high=delta.topk(k,1).values.mean(1)
    lo[ids]=t.maximum(lo[ids],low)
    hi[ids]=t.minimum(hi[ids],high)
    assert (low<=high+1e-8).all()
    for w,others in zip(words,ix.tolist()):active[w].update(others)


def solve(p,workers=10,k=200):
    start=time.monotonic()
    pt=p.T.contiguous().cpu().numpy()
    p=p.double()
    lo,hi,v=top(p,k)
    base=lo.clone()
    upper=hi.clone()
    rounds=[]
    active={}
    for reps,size in [(12,512),(12,None),(36,None)]:
        mask,_,cut,other=unsure(lo,hi)
        ids=hi.masked_fill(~mask,-1.).argsort(descending=True,stable=True)[:int(mask.sum())][:size]
        if not len(ids):break
        for g in ids.split(768):
            if size is None:g=g[hi[g]>=lo.topk(64).values[-1]-1e-10]
            if not len(g):continue
            rivals=screen(p,g,k,reps,lo,hi,v)
            for w,z in zip(g.tolist(),rivals.tolist()):active.setdefault(w,set()).update(z)
        mask,_,cut,other=unsure(lo,hi)
        r=[reps,len(ids),int(mask.sum()),float(cut),float(other),round(time.monotonic()-start,2)]
        rounds.append(r)
        print('screen',r)
        if int(mask.sum())<=90:break
    with warnings.catch_warnings(),ThreadPoolExecutor(max_workers=workers) as pool:
        warnings.simplefilter('ignore',OptimizeWarning)
        for step in range(50):
            mask,cert,cut,other=unsure(lo,hi)
            if not mask.any():break
            if step>0 and (other-cut)<1e-9:break
            ids=mask.nonzero().flatten()
            for w,z in zip(ids.tolist(),v[ids].tolist()):active.setdefault(w,set()).add(z)
            for g in ids.split(96):
                refine(p,g,active,pool,pt,k,lo,hi)
            mask,cert,cut,other=unsure(lo,hi)
            r=['lp',len(ids),int(mask.sum()),float(cut),float(other),round(time.monotonic()-start,2)]
            rounds.append(r)
            print('LP',r)
    mask,cert,cut,other=unsure(lo,hi)
    assert (lo<=hi+1e-8).all()
    outside=hi.clone()
    outside[cert]=-2.
    near=outside.topk(10).indices
    def ids(x):return x.argsort(descending=True,stable=True)[:64]
    info=dict(rounds=rounds,lower=float(cut),upper=float(other),ambiguous=mask.nonzero().flatten().tolist(),
        chosen=cert.tolist(),plain=ids(upper).tolist(),old=ids(base).tolist(),
        low_inside=lo[cert].tolist(),high_outside=hi[near].tolist(),near=near.tolist(),
        changes=int((~t.isin(cert,ids(base))).sum()),nonpositive_old=int((base[cert]<=0).sum()),
        seconds=time.monotonic()-start)
    print('chosen',len(p),info['changes'],info['nonpositive_old'],info['lower'],info['upper'])
    return info


@t.inference_mode()
def run(j):
    V,m,A,G,Q,B,T=load_words(j)
    halves=t.tensor(np.random.default_rng(42).permutation(len(G)),device=G.device).chunk(2)
    out={'device':t.cuda.get_device_name(),'index':[],'workers':10}
    for g in [G,G[halves[0]],G[halves[1]]]:
        out['index'].append(solve(post(g,T)))
    out.update(peak=t.cuda.max_memory_allocated())
    save('witness_solve',j,out)


if __name__=='__main__':
    init()
    for j in '12':run(j)
    print('DONE')
