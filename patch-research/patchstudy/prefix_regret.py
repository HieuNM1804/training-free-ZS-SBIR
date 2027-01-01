"""Recover pairwise order lost to tying photo codes. No sketch bank."""
from tied_address import addr,compress,stat,report,table,paths,np,t,init,save,load_words,post,measure,interval
from heapq import heappush,heappop


def solve(M,code,rule,grant=256):
    pending=[]
    leaves=[]
    steps=[]
    def insert(pool,i,w):
        x=M[pool]
        n=len(x)
        if n<2:return
        if rule=='size':
            wt=n
            l=pool[x[:,w].argsort(stable=True)[:n//2]]
            r=pool[x[:,w].argsort(stable=True)[n//2:]]
            col=w
        else:
            dev=x-x.mean(0)
            u=dev.clamp_min(0).sum(0)
            if rule=='mse':
                a=(dev>0).sum(0)
                rate=n*u.square()/(a*(n-a)).clamp_min(1)
            else:rate=n*u
            col=w if rule=='own' else int(rate.argmax())
            wt=float(rate[col])
            mask=dev[:,col]>0
            if not mask.any() or mask.all():return
            l=pool[mask]
            r=pool[~mask]
        heappush(pending,(-wt,i,w,col,l,r))
    for v in code.unique().tolist():
        pool=(code==v).nonzero().flatten()
        insert(pool,len(leaves),v)
        leaves.append(pool)
    while len(leaves)<grant:
        wt,i,w,c,l,r=heappop(pending)
        steps.append([float(-wt),int(w!=c)])
        leaves[i]=l
        insert(l,i,w)
        insert(r,len(leaves),w)
        leaves.append(r)
    z=t.empty(len(M),device=M.device,dtype=t.uint8)
    for i,a in enumerate(leaves):z[a]=i
    assert z.unique().numel()==grant
    return z.long(),sum(x[1] for x in steps)


def shuffled(first,codes):
    rng=np.random.default_rng(42)
    orig=first.cpu().numpy()
    idx=np.arange(len(orig))
    for w in np.unique(orig):
        a=np.flatnonzero(orig==w)
        idx[a]=rng.permutation(a)
    assert t.equal(first,first[idx])
    return codes[idx]


def utility(M):
    coeff=t.arange(1-len(M),len(M),2,device=M.device,dtype=M.dtype)
    return (M.sort(0).values*coeff[:,None]).sum(0)


def exact_check(M):
    r=M[:10]
    x=r-r.mean(0)
    masks=((t.arange(1024,device=M.device)[:,None]>>t.arange(10,device=M.device))%2).double()
    cmp=(masks@x).abs().amax(0)
    diff=(x.clamp_min(0).sum(0)-cmp).abs().max()
    assert diff<1e-10
    return float(diff)


def score(j,M,codes,a,L,Y,names):
    y=Y.cuda()
    full=utility(M)
    rows={}
    summary={}
    for k,code in codes.items():
        ids,g,n,B,H=compress(M,code)
        counts=H@t.nn.functional.one_hot(L,len(names)).double()
        s=B[g]
        u=utility(s)
        assert (u<=full+1e-7).all()
        summary[k]=dict(groups=len(ids),largest=int(n.max()),unlike=float(counts.max(1).values.sum()/len(M)),
             tied=float((n*(n-1)).sum()/(len(M)*(len(M)-1))),kept=float(u.sum()/full.sum()),
             per_term=float((u/full).mean()))
        for seed in range(42,47):
            e=table(s,L,y,j,seed)
            rows.setdefault(k,[]).append(e[y,a].cpu())
        print(k,round(float(t.stack(rows[k]).mean(0)[:,0].mean()),3),summary[k])
    for seed in range(42,47):
        e=table(M,L,y,j,seed)
        rows.setdefault('query',[]).append(e[y,a].cpu())
    return rows,summary


def fp_rows(j,V,m,L,Y):
    perm=t.tensor(np.random.default_rng(42).permutation(len(L)),device=L.device)
    out=[]
    for i in range(0,len(Y),512):
        sl=slice(i,i+512)
        s=V[sl,0].cuda()@m.G.T
        out.append(measure(s[:,perm],L[perm],Y[sl].cuda(),j).cpu())
    return t.cat(out).double()


@t.inference_mode()
def run(j):
    V,m,A,G,Q,B,T=load_words(j)
    M,q,a,code,U=addr(Q,G,T)
    codes=dict(coarse=code)
    different={}
    for rule in ('pair','own','mse','size'):
        codes[rule],different[rule]=solve(M,code,rule)
    codes['sham']=shuffled(code,codes['pair'])
    names,_,gl,_,Y=paths('sketchy_'+j)
    rows,summary=score(j,M,codes,a,gl.cuda(),Y,names)
    out=dict(index=summary,different=different,error=exact_check(M),device=t.cuda.get_device_name())
    out['tie']={k:stat(x,Y) for k,x in rows.items()}
    r={k:t.stack(x).double().mean(0) for k,x in rows.items()}
    r['fp']=fp_rows(j,V,m,gl.cuda(),Y)
    out.update(report(r,names,Y,'pair',('fp','query','coarse','size','own','mse','sham')))
    out.update(peak=t.cuda.max_memory_allocated())
    save('prefix_regret',j,out)


if __name__=='__main__':
    init()
    for j in '12':run(j)
    print('DONE')
