"""Word-conditioned photo retrieval and fixed points of renaming on a frozen table."""
from two_word import post,init,save,paths,measure,np,t,load_words,assess
from lexical_transfer import make,interval


def fixed(p,ks):
    n,d=p.shape
    selected={k:[] for k in ks}
    best={k:[] for k in ks}
    diag={k:[] for k in ks}
    for i in range(0,d,2048):
        ix=p[:,i:i+2048].T.contiguous().argsort(dim=1,descending=True,stable=True)[:,:max(ks)]
        w=t.zeros(len(ix),n,device=p.device)
        for k in ks:
            w.scatter_(1,ix[:,:k],1.)
            total=w@p
            v,u=total.max(1)
            selected[k].append(u)
            best[k].append(v/k)
            diag[k].append(total[:,i:i+len(ix)].diagonal().clone()/k)
    ids=t.arange(d,device=p.device)
    sets={}
    meta={}
    for k in ks:
        h=t.cat(selected[k])
        m=t.cat(best[k])
        s=t.cat(diag[k])
        err=float((m-s[h]).max())
        assert err<1e-5
        a=ids[h==ids]
        size=len(a)
        assert size>0
        cur=h.clone()
        steps=1
        while (cur!=h[cur]).any() and steps<100:
            cur=h[cur]
            steps+=1
        assert t.equal(cur,h[cur])
        sets['fixed'+str(k)]=a
        sets['top'+str(k)]=s.argsort(descending=True,stable=True)[:size]
        sets['all'+str(k)]=h.unique()
        meta[str(k)]=dict(size=size,all=len(h.unique()),depth=steps,err=err,
                     no_single=int((~t.isin(a,p.argmax(1).unique())).sum()),terms=a.tolist())
    return sets,meta


def order(x,T,ks=(200,)):
    p,M,W=make(x,T)
    del W
    sets,meta=fixed(p,ks)
    freq=M.mean(0).argsort(descending=True,stable=True)
    raw=p.mean(0).argsort(descending=True,stable=True)
    for k in ks:
        n=len(sets['fixed'+str(k)])
        sets['freq'+str(k)]=freq[:n]
        sets['raw'+str(k)]=raw[:n]
    sets['reference']=freq[:64]
    print('index',len(x),[(k,v['size'],v['all'],v['depth']) for k,v in meta.items()])
    return M,sets,meta


def evaluate(j,V,m,G,Q,B,T,Y,L,pool,source,target):
    choices=source[1]
    M=target[0]
    pi=M.mean(0)
    perm=t.tensor(np.random.default_rng(42).permutation(len(pool)),device=G.device)
    gl=L[pool[perm]]
    D={k:post(G[pool],T[v]) for k,v in choices.items()}
    z=post(B[pool],T)
    rows={}
    mx=[]
    for i in range(0,len(Q),512):
        sl=slice(i,i+512)
        q=post(Q[sl],T)
        y=Y[sl].cuda()
        mx.append((q*pi).argmax(1))
        s={k:q[:,v]@D[k].T for k,v in choices.items()}
        s.update(fp=V[sl,0].cuda()@m.G[pool].T,p376=q@z.T,qg=q@M.T)
        for k,d in s.items():
            rows.setdefault(k,[]).append(measure(d[:,perm],gl,y,j).cpu())
    chosen=t.cat(mx)
    coverage={k:float(t.isin(chosen,v).float().mean()) for k,v in choices.items()}
    return {k:t.cat(v).double() for k,v in rows.items()},coverage


def report(rows,names,Y,main='fixed200',refs=('fp','p376','qg','top200','freq200','reference')):
    out=assess({k:[v] for k,v in rows.items()},Y,main)
    y=Y.numpy()
    out['by_class']={names[c]:[int((y==c).sum()),*[float(rows[k][y==c,0].mean()) for k in (main,*refs)]] for c in np.unique(y)}
    print({k:round(v[0],3) for k,v in out['metrics'].items()})
    return out


@t.inference_mode()
def run(j):
    V,m,A,G,Q,B,T=load_words(j)
    names,_,gl,_,Y=paths('sketchy_'+j)
    args=(j,V,m,G,Q,B,T,Y,gl.cuda())
    x=order(G,T,(100,200,400))
    r,c=evaluate(*args,t.arange(len(G),device=G.device),x,x)
    out=dict(whole=report(r,names,Y),index=[x[2]],coverage=[c])
    del x
    halves=t.tensor(np.random.default_rng(42).permutation(len(G)),device=G.device).chunk(2)
    half=[order(G[ids],T) for ids in halves]
    rows=[]
    for i in range(2):
        r,c=evaluate(*args,halves[i],half[1-i],half[i])
        out['index'].append(half[1-i][2])
        out['coverage'].append(c)
        rows.append(r)
    out.update(transfer=report({k:(a+rows[1][k])/2 for k,a in rows[0].items()},names,Y),
               device=t.cuda.get_device_name(),peak=t.cuda.max_memory_allocated())
    x,y=[set(h[2]['200']['terms']) for h in half]
    out['common']=[len(x&y),len(x|y)]
    save('self_naming',j,out)


if __name__=='__main__':
    init()
    for j in '12':run(j)
    print('DONE')
