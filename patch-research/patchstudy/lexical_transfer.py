"""Discover terms on disjoint images, then separate context from normalization."""
from two_word import post,init,save,paths,measure,np,t,load_words,context,assess
from cond_grade import interval


def squared(P):
    a=P.square()
    return a/a.sum(1,keepdim=True)


def make(x,T):
    n=len(x)
    h=context(x,200)
    W=t.zeros(n,n,device=x.device).scatter_(1,h,1/200)
    p=post(x,T)
    m=W@p
    return p,squared(m),W


def choices(p,M,seed):
    leaders=M.argmax(1).unique()
    n=len(leaders)
    freq=lambda a:a.mean(0).argsort(descending=True,stable=True)[:n]
    rand=t.tensor(np.random.default_rng(seed).permutation(M.size(1))[:n],device=M.device)
    return dict(leaders=leaders,common=freq(M),rawcommon=freq(p),random=rand)


def test(j,V,m,G,Q,B,T,Y,L,pool,source,S):
    p,M,W=source
    sel=S['leaders']
    ix=M.argmax(1)
    out=dict(n=len(pool),terms=len(sel),coverage={k:float(t.isin(ix,v).float().mean()) for k,v in S.items()})
    bank={}
    for name,s in S.items():
        g=post(G[pool],T[s])
        bank[name]=(s,g)
        bank[name+'_b']=(s,post(B[pool],T[s]))
        bank[name+'_ctx']=(s,squared(W@g))
        if name=='leaders':
            bank.update(cut=(s,M[:,s]),direct_square=(s,squared(g)),direct_cut=(s,p[:,s]))
    perm=t.tensor(np.random.default_rng(42).permutation(len(pool)),device=G.device)
    targets=L[pool[perm]]
    rows={}
    native_B=post(B[pool],T)
    for i in range(0,len(Q),512):
        sl=slice(i,i+512)
        q=post(Q[sl],T)
        y=Y[sl].cuda()
        scores={k:q[:,s]@D.T for k,(s,D) in bank.items()}
        scores.update(qg=q@M.T,direct_full=q@p.T,p376=q@native_B.T,fp=V[sl,0].cuda()@m.G[pool].T)
        for k,a in scores.items():
            rows.setdefault(k,[]).append(measure(a[:,perm],targets,y,j).cpu())
    print(j,out)
    return out,{k:t.cat(r) for k,r in rows.items()}


def summary(rows,Y):
    a=assess({k:[x] for k,x in rows.items()},Y,'leaders')
    a['contrasts']={k+'-'+v:interval((rows[k][:,0].double()-rows[v][:,0].double()).numpy(),Y) for k,v in
                 [('leaders_ctx','cut'),('leaders_ctx','direct_square'),('leaders_ctx','common_ctx'),
                  ('leaders_ctx','rawcommon_ctx'),('cut','qg'),('leaders_b','p376'),('leaders_b','common_b')]}
    print({k:round(v[0],3) for k,v in a['metrics'].items()})
    return a


@t.inference_mode()
def run(j):
    V,m,A,G,Q,B,T=load_words(j)
    _,_,gl,_,Y=paths('sketchy_'+j)
    args=(j,V,m,G,Q,B,T,Y,gl.cuda())
    n=len(G)
    all_photos=t.arange(n,device=G.device)
    full=make(G,T)
    info,z=test(*args,all_photos,full,choices(*full[:2],42))
    out=dict(device=t.cuda.get_device_name(),whole=dict(info,**summary(z,Y)))
    del full
    halves=t.tensor(np.random.default_rng(42).permutation(n),device=G.device).chunk(2)
    matrices=[make(G[h],T) for h in halves]
    draws=[choices(*x[:2],42) for x in matrices]
    info=[]
    pair=[]
    for i in range(2):
        measures,rows=test(*args,halves[i],matrices[i],draws[1-i])
        info.append(dict(measures,metrics={k:a.double().mean(0).tolist() for k,a in rows.items()}))
        pair.append(rows)
    avg={k:(v.double()+pair[1][k].double())/2 for k,v in pair[0].items()}
    out.update(transfer=summary(avg,Y),halves=info,peak=t.cuda.max_memory_allocated())
    save('lexical_transfer',j,out)


if __name__=='__main__':
    init()
    for j in '12':run(j)
    print('DONE')
