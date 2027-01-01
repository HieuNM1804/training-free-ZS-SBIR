"""Intervene on off-diagonal evidence holding sketch decisions fixed."""
from shared_table import fit,projection,read,paths,post,load_words,init,save,t,np,fn,evaluate_lists,measure
from lexical_transfer import interval
from two_word import assess


def entropy(B,n,u):
    joint=B*n[:,None]
    ii=t.arange(len(u),device=B.device)
    diag=joint[ii,u].clone()
    off=joint.clone()
    off[ii,u]=0
    a,b=off.sum(1),off.sum(0)
    assert a.min()>0 and b.min()>0
    Y=t.ones_like(off)
    Y[ii,u]=0
    for i in range(200):
        Y*=a[:,None]/Y.sum(1,keepdim=True)
        Y*=b/Y.sum(0)
        if (i+1)%10==0 and (Y.sum(1)-a).abs().max()<1e-9:break
    Y[ii,u]=diag
    error=max(float((Y.sum(k)-joint.sum(k)).abs().max()) for k in (0,1))
    assert error<1e-7 and t.equal(Y[ii,u],diag)
    return Y/n[:,None],error


def controls(B,n,u,p,G,U):
    r=G.device
    O=t.eye(256,device=r,dtype=B.dtype)
    I=O[u]
    W=(p.argmax(1)[None]==u[:,None]).double()/n[:,None]
    R=W@G.double()
    E=fn.normalize(R)
    H=U.clone()
    H[u]=E
    P=O.clone()
    P[u]=B
    top=p.topk(16,1).indices
    runner=W@O[top[:,1]]
    both=W@t.zeros_like(p).scatter_(1,top,1.)
    me,err=entropy(B,n,u)
    bank=dict(true=B,entropy=me,identity=I,words=U[u]@U.T,means=E@H.T,
               names=E@U.T,groups=B@P.T,runner=runner+2*I,top16=both+2*I)
    for seed in [42,43,44]:
        gen=t.Generator(device=r).manual_seed(seed)
        m=t.rand(B.shape,generator=gen,device=r).masked_fill(I.bool(),-1.)
        dest=m.argsort(dim=0)
        source=I.argsort(descending=True,stable=True,dim=0)
        alt=t.empty_like(B).scatter_(0,dest,B.gather(0,source))
        assert t.equal(alt[I.bool()],B[I.bool()]) and t.equal(alt.sort(0).values,B.sort(0).values)
        bank['mix'+str(seed)]=alt
    return bank,err


def evaluate(j,V,m,A,G,Q,B0,T,gl,y,ids,src):
    U,u,n,B,p=fit(G[src],T)
    X=post(G[ids].double(),U)
    code=X[:,u].argmax(1).byte().long()
    q=post(A.double(),U)
    C=projection(B,n)
    counts=B.new_zeros(256)
    counts[u]=n
    pick=dict(diag=(q*C.diag()).argmax(1),corr=read(q,C),raw=q.argmax(1),
              mass=(q*(n@B)).argmax(1),size=(q*counts.sqrt()).argmax(1))
    bank,err=controls(B,n,u,p,G[src],U)
    L,Y=gl[ids],y.cuda()
    perms=[t.tensor(np.random.default_rng(v).permutation(len(ids)),device=G.device) for v in range(42,47)]
    r={}
    for name,S in bank.items():
        e=evaluate_lists(S.T,code,L,Y,j,perms)
        for k in (pick if name=='true' else ('diag','corr')):
            r[k+'_'+name]=e[:,Y,pick[k]].mean(0).cpu()
    for k in ('diag','corr'):
        r[k+'_sham']=t.stack([r[k+'_mix'+str(s)] for s in (42,43,44)]).mean(0)
    pi=perms[0]
    scores={}
    P=post(B0[ids],T)
    for i in range(0,len(Q),512):
        sl=slice(i,i+512)
        for k,d in [('fp',V[sl,0].cuda()@m.G[ids].T),('p376',post(Q[sl],T)@P.T)]:
            scores.setdefault(k,[]).append(measure(d[:,pi],L[pi],Y[sl],j).cpu())
    r.update({k:t.cat(x).double() for k,x in scores.items()})
    return r,err


def summary(r,y):
    data=assess({k:[v] for k,v in r.items()},y,'diag_true')
    data['lookup']={k:interval((r['corr_true'][:,0]-v[:,0]).numpy(),y) for k,v in r.items() if k.startswith('corr_')}
    print({k:round(v[0],3) for k,v in data['metrics'].items() if 'mix' not in k})
    return data


@t.inference_mode()
def run(j):
    V,m,A,G,Q,B,T=load_words(j)
    names,_,gl,_,Y=paths('sketchy_'+j)
    args=(j,V,m,A,G,Q,B,T,gl.cuda(),Y)
    ids=t.arange(len(G),device=G.device)
    r,c=evaluate(*args,ids,ids)
    out=dict(whole=summary(r,Y),errors=[c])
    halves=t.tensor(np.random.default_rng(42).permutation(len(G)),device=G.device).chunk(2)
    a=[]
    for i in range(2):
        r,c=evaluate(*args,halves[i],halves[1-i])
        a.append(r)
        out['errors'].append(c)
    out.update(transfer=summary({k:(v+a[1][k])/2 for k,v in a[0].items()},Y),
               device=t.cuda.get_device_name(),peak=t.cuda.max_memory_allocated())
    save('table_intervention',j,out)


if __name__=='__main__':
    init()
    for j in '12':run(j)
    print('DONE')
