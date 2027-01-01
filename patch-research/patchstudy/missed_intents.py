"""A single tie order to separate compression losses from a scoring failure."""
from shared_table import fit,projection,paths,post,load_words,init,save,t,np
from lexical_transfer import make,interval
from independent_ties import partition


def values(d,lab,y,code):
    ix=d.argsort(dim=1,descending=True,stable=True)
    r=(lab[ix]==y[:,None]).float()
    v=r.cumsum(1)
    ap=r*v/t.arange(1,r.size(1)+1,device=r.device)
    best=ix[:,:200]
    groups=code[best].sort(1).values
    unique=1+(groups[:,1:]!=groups[:,:-1]).sum(1)
    return t.stack([100*ap.sum(1)/v[:,-1],100*ap[:,:200].sum(1)/v[:,199].clamp_min(1),
        v[:,99],v[:,199]/2,*[(v[:,k-1]==0)*100 for k in [10,50,100,200]],unique,v[:,199]],1)


def comparison(x,y,lab):
    a=x[:,7]
    b=y[:,7]
    return dict(delta_miss=interval(a-b,lab),lost=int(((a>0)&(b==0)).sum()),recovered=int(((a==0)&(b>0)).sum()),
         both=int(((a>0)&(b>0)).sum()))


@t.inference_mode()
def run(j):
    V,m,A,G,Q,B0,T=load_words(j)
    U,u,n,B,p=fit(G,T)
    code=p[:,u].argmax(1)
    z=projection(B,n)
    D,enc,_=partition(p)
    D=D[enc(p)]
    Z=p-p.mean(0)
    old=Z.T@(Z/Z.norm(dim=0))
    P=post(B0,T)
    _,F,_=make(G,T)
    _,_,gl,_,Y=paths('sketchy_'+j)
    pi=t.tensor(np.random.default_rng(42).permutation(len(G)),device=G.device)
    L=gl.cuda()[pi]
    y=Y.cuda()
    lookup=B[code[pi]].T.contiguous()
    ix=lookup.argsort(dim=1,descending=True,stable=True)[:,:200]
    label_hit=(L[ix][None]==y.unique()[:,None,None])
    assert t.equal(y.unique(),t.arange(len(y.unique()),device=y.device))
    rows={}
    miss={}
    for i in range(0,len(Y),384):
        sl=slice(i,i+384)
        full=post(Q[sl],T)
        def add(k,d):
            rows.setdefault(k,[]).append(values(d[:,pi],L,y[sl],code[pi]).cpu())
        add('fp',V[sl,0].cuda()@m.G.T)
        add('native',A[sl]@G.T)
        add('p376',full@P.T)
        add('qg',full@F.T)
        for tag,sk in [('a',A),('q',Q)]:
            q=post(sk[sl].double(),U)
            chosen=(q@z).argsort(dim=1,descending=True,stable=True)[:,:16]
            a=chosen[:,0]
            add(tag+'00',q@p.T)
            add(tag+'01',(q@B.T)[:,code])
            add(tag+'10',p.T[a])
            add(tag+'11',B.T[a][:,code])
            add(tag+'_median',D.T[(q@old).argmax(1)])
            add(tag+'_diag',B.T[(q*z.diag()).argmax(1)][:,code])
            hits=label_hit[y[sl,None],chosen]
            stats=[]
            for k in (1,2,4,8,16):
                stats.extend([~hits[:,:k].any((1,2)),~hits[:,:k,:200//k].any((1,2))])
            miss.setdefault(tag,[]).append(t.stack(stats,1).float().cpu()*100)
    r={k:t.cat(v).double().numpy() for k,v in rows.items()}
    out={'metrics':{k:v.mean(0).tolist() for k,v in r.items()},
         'vs_fp':{k:comparison(v,r['fp'],Y) for k,v in r.items()},
         'vs_a11':{k:comparison(v,r['a11'],Y) for k,v in r.items()},
         'device':t.cuda.get_device_name(),'peak':t.cuda.max_memory_allocated(),'effects':{}}
    for tag,v in miss.items():
        d=t.cat(v).double().numpy()
        base,s,p,b=[r[tag+k][:,7] for k in ('00','10','01','11')]
        assert np.array_equal(d[:,0],b)
        out['effects'][tag]=dict(sketch=interval(((b-p)+(s-base))/2,Y),photo=interval(((b-s)+(p-base))/2,Y),
             misses=[interval(c,Y) for c in d.T],both_better=[int(((b>0)&(c==0)).sum()) for c in d.T],
             both_worse=[int(((b==0)&(c>0)).sum()) for c in d.T])
    print(j,{k:[round(v[x],2) for x in (int(j)-1,7,8)] for k,v in out['metrics'].items()})
    save('missed_intents',j,out)


if __name__=='__main__':
    init()
    for j in '12':run(j)
    print('DONE')
