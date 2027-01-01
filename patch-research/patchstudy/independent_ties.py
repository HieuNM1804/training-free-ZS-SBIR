"""One unseen photo or sketch at a time after freezing the source code table."""
from tied_address import addr,compress,report,paths,np,t,init,save,load_words,measure,post,make
from address_precise import columns,read
from address_controls import evaluate_lists,real
from prefix_regret import solve


def partition(P):
    lead=P.argmax(1)
    split=solve(P,lead,'size')[0]
    ids,g,n,D,W=compress(P,split)
    pos=P.max(1).values
    lower=t.full((256,),2.,device=P.device,dtype=P.dtype).scatter_reduce_(0,g,pos,'amin')
    owner=lead[t.zeros(256,dtype=t.long,device=P.device).scatter_(0,g,t.arange(len(P),device=P.device))]
    assert (owner[g]==lead).all()
    terms=lead.unique()
    def encode(X):
        h,u=X[:,terms].max(1)
        parent=terms[u]
        pick=lower[None,:].expand(len(X),-1).masked_fill(owner[None,:]!=parent[:,None],-2.)
        # If a value is below the first training order statistic, use the lowest bin.
        code=pick.masked_fill(pick>h[:,None],-1.).argmax(1)
        missing=lower[code]>h
        first=pick.masked_fill(pick<0,2.).argmin(1)
        return t.where(missing,first,code).byte().long()
    replay=encode(P)
    if not t.equal(replay,g):
        # If the median cut bisected equal scores, reassign all equal values to the upper bin.
        bad=(replay!=g)
        assert (pos[bad]==lower[replay[bad]]).all()
        ids,_,_,D,_=compress(P,replay)
        assert len(ids)==256
        print('boundary ties remapped',len(P),int(bad.sum()))
        assert t.equal(replay,encode(P))
    return D,encode,terms


def semi(j,Q,G,T,ids,src,M,sel,L,Y,perms,only=False):
    S=T[sel].double()
    P=post(G[src].double(),S)
    X=post(G[ids].double(),S)
    q=post(Q.double(),S)
    D,encode,terms=partition(P)
    code=encode(X)
    Z=P-P.mean(0)
    a=read(q,Z.T@columns(Z))
    sc=evaluate_lists(D.T,code,L,Y,j,perms)
    out={'test':sc[:,Y,a].mean(0).cpu()}
    info=dict(leaders=len(terms),used=len(code.unique()),unseen=int((~t.isin(X.argmax(1),terms)).sum()))
    if only:return out,info
    out['raw']=sc[:,Y,q.argmax(1)].mean(0).cpu()
    out['diag']=sc[:,Y,(q*Z.norm(dim=0)).argmax(1)].mean(0).cpu()
    A=M[:,sel].double()
    A-=A.mean(0)
    out['qg_source']=sc[:,Y,read(q,A.T@columns(A))].mean(0).cpu()
    out['soft']=real(q@D.T,code,L,Y,j,perms).mean(0).cpu()
    from address_precise import table
    out['query']=t.stack([table(X,L,Y,j,seed)[Y,a] for seed in range(42,47)]).double().mean(0).cpu()
    out['dense']=t.cat([measure((v@X.T)[:,perms[0]],L[perms[0]],Y[i*512:i*512+len(v)],j).cpu()
                         for i,v in enumerate(q.split(512))]).double()
    return out,info


def evaluate(j,V,m,G,Q,B,T,gl,y,ids,src,target,source):
    L,Y=gl[ids],y.cuda()
    perms=[t.tensor(np.random.default_rng(s).permutation(len(ids)),device=G.device) for s in range(42,47)]
    sel=source[0].mean(0).argsort(descending=True,stable=True)[:256]
    r,info=semi(j,Q,G,T,ids,src,source[0],sel,L,Y,perms)
    ro,more=semi(j,Q,G,T,ids,src,source[0],source[1],L,Y,perms,True)
    r['nograph']=ro['test']
    pi=perms[0]
    z=post(B[ids],T)
    store={}
    for start in range(0,len(Q),512):
        sl=slice(start,start+512)
        q=post(Q[sl],T)
        for k,v in [('p376',q@z.T),('qg',q@target[0].T),('fp',V[sl,0].cuda()@m.G[ids].T)]:
            store.setdefault(k,[]).append(measure(v[:,pi],L[pi],Y[sl],j).cpu())
    r.update({k:t.cat(v).double() for k,v in store.items()})
    return r,dict(main=info,nograph=more)


def summary(r,names,Y):
    return report(r,names,Y,'test',('fp','qg','p376','query','soft','dense','diag','raw','nograph'))


def source(x,T):
    p,M,_=make(x,T)
    return M,p.mean(0).argsort(descending=True,stable=True)[:256]


@t.inference_mode()
def run(j):
    V,m,A,G,Q,B,T=load_words(j)
    names,_,gl,_,Y=paths('sketchy_'+j)
    args=(j,V,m,G,Q,B,T,gl.cuda(),Y)
    x=source(G,T)
    ids=t.arange(len(G),device=G.device)
    r,c=evaluate(*args,ids,ids,x,x)
    out=dict(whole=summary(r,names,Y),index=[c])
    del x
    halves=t.tensor(np.random.default_rng(42).permutation(len(G)),device=G.device).chunk(2)
    half=[source(G[h],T) for h in halves]
    a=[]
    for i in range(2):
        r,c=evaluate(*args,halves[i],halves[1-i],half[i],half[1-i])
        a.append(r)
        out['index'].append(c)
    out.update(transfer=summary({k:(v+a[1][k])/2 for k,v in a[0].items()},names,Y),
               device=t.cuda.get_device_name(),peak=t.cuda.max_memory_allocated())
    save('independent_ties',j,out)


if __name__=='__main__':
    init()
    for j in '12':run(j)
    print('DONE')
