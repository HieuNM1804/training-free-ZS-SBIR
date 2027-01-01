"""Two byte indices with a shared table. Exact random tie order per seed."""
from address_precise import columns,read,table
from two_word import init,save,paths,measure,np,t,load_words,assess
from lexical_transfer import make,interval,post
from self_naming import report


def compress(M,code):
    n=len(M)
    ids,g,cnt=code.unique(sorted=True,return_inverse=True,return_counts=True)
    A=t.zeros(len(ids),n,device=M.device,dtype=M.dtype)
    A[g,t.arange(n,device=M.device)]=1
    B=(A@M)/cnt[:,None]
    return ids,g,cnt,B,A


def addr(Q,G,T):
    p,F,W=make(G,T)
    sel=F.mean(0).argsort(descending=True,stable=True)[:256]
    M=F[:,sel].double().contiguous()
    Z=M-M.mean(0)
    C=Z.T@columns(Z)
    q=post(Q.double(),T[sel].double())
    j=read(q,C)
    code=M.argmax(1).byte().long()
    return M,q,j,code,T[sel].double()


def stat(vals,Y):
    y=Y.numpy()
    v=t.stack(vals)
    return dict(means=v.mean(1).tolist(),mean_ci=interval(v.mean(0)[:,0].numpy(),y),
           mean_query_sd=float(v[:,:,0].std(0).mean()))


@t.inference_mode()
def run(j):
    V,m,A,G,Q,B,T=load_words(j)
    M,q,a,code,U=addr(Q,G,T)
    ids,g,cnt,D,one=compress(M,code)
    n=len(M)
    names,_,gl,_,Y=paths('sketchy_'+j)
    L,y=gl.cuda(),Y.cuda()
    ncls=len(names)
    classes=t.arange(ncls,device=L.device)
    counts=one@t.nn.functional.one_hot(L,ncls).double()
    purity=float(counts.max(1).values.sum()/n)
    oracle=counts/cnt[:,None]
    lookup={'double':D,'equal':(ids[:,None]==t.arange(256,device=L.device)).double(),'word':U[ids]@U.T}
    out=dict(used=len(ids),queries=len(a.unique()),purity=purity,largest=int(cnt.max()),bytes=n,
             matrix_elements=256*len(ids),device=t.cuda.get_device_name())
    rows={}
    def update(k,v):
        rows.setdefault(k,[]).append(v.double().cpu())
    for seed in range(42,47):
        perm=t.tensor(np.random.default_rng(seed).permutation(n),device=G.device)
        for k,M0 in {**lookup,'oracle':oracle}.items():
            e=table(M0[g],L,y,j,seed)
            update(k,e[y,a] if k!='oracle' else e[y,y])
            if k=='double':
                best=e[:,:,0].argmax(1)
                update('best',e[y,best[y]])
        e=table(M,L,y,j,seed)
        update('query',e[y,a])
        out_rows={}
        for start in range(0,len(q),512):
            sl=slice(start,start+512)
            for k,d in [('photo',q[sl]@D.T),('direct',q[sl][:,ids])]:
                out_rows.setdefault(k,[]).append(measure(d[:,g[perm]],L[perm],y[sl],j).cpu())
        for k,v in out_rows.items():update(k,t.cat(v))
    z=post(B,T)
    perm=t.tensor(np.random.default_rng(42).permutation(n),device=G.device)
    bases={}
    for start in range(0,len(q),512):
        sl=slice(start,start+512)
        for k,s in [('dense',q[sl]@M.T),('fp',V[sl,0].cuda()@m.G.T),('p376',post(Q[sl],T)@z.T)]:
            bases.setdefault(k,[]).append(measure(s[:,perm],L[perm],y[sl],j).cpu())
    out['tie']={k:stat(x,Y) for k,x in rows.items()}
    r={k:t.stack(x).mean(0) for k,x in rows.items()}
    r.update({k:t.cat(x).double() for k,x in bases.items()})
    out.update(report(r,names,Y,'double',('fp','p376','dense','query','photo','direct','best','oracle')))
    effect=((r['double']-r['photo'])+(r['query']-r['dense']))*.5
    out['sketch']=interval(effect[:,0].numpy(),Y)
    out['photo']=interval((r['double']-r['dense']-effect)[:,0].numpy(),Y)
    out['peak']=t.cuda.max_memory_allocated()
    print(j,out['used'],purity,out['sketch'],out['photo'])
    save('tied_address',j,out)


if __name__=='__main__':
    init()
    for j in '12':run(j)
    print('DONE')
