"""Frozen CLIP, one source table, one byte per endpoint."""
from tied_address import compress,report,paths,np,t,init,save,load_words,measure,post
from address_precise import columns,read
from address_controls import evaluate_lists,real
from prefix_regret import fp_rows
import torch.nn.functional as fn


def fit(x,T):
    freq=post(x,T).mean(0)
    sel=freq.argsort(descending=True,stable=True)[:256]
    U=T[sel].double()
    p=post(x.double(),U)
    ids,g,n,B,W=compress(p,p.argmax(1))
    assert t.equal(p[:,ids].argmax(1),g)
    return U,ids,n.double(),B,p


def projection(B,n):
    D=(B-n@B/n.sum())*n.sqrt()[:,None]
    return D.T@columns(D)


def check(B,n,q,choice):
    # Sum over distinct pairs of occupied addresses, including multiplicities.
    i,h=t.triu_indices(len(B),len(B),1,device=B.device)
    A=(B[i]-B[h])*(n[i]*n[h]).sqrt()[:,None]
    s=fn.normalize(q[:32]@A.T)@columns(A)
    err=float((s.max(1).values-s.gather(1,choice[:32,None]).squeeze(1)).max())
    assert err<1e-9
    return err


def policies(B,n,ids,p,q):
    C=projection(B,n)
    a=read(q,C)
    Z=p-p.mean(0)
    response=q@B.T
    z=response.argmax(1)
    closest=(fn.normalize(q)@fn.normalize(B).T).argmax(1)
    old=read(q,Z.T@columns(Z))
    o=dict(test=a,raw=q.argmax(1),diag=(q*C.diag()).argmax(1),mass=(q*(n@B)).argmax(1),
           equal=read(q,projection(B,t.ones_like(n))),old=old,dot=ids[z],cosine=ids[closest])
    return o,response,z,closest


def evaluate(j,V,m,A,G,Q,B0,T,gl,y,ids,src):
    U,u,n,B,p=fit(G[src],T)
    X=post(G[ids].double(),U)
    code=X[:,u].argmax(1).byte().long()
    q=post(A.double(),U)
    o,s,z,closest=policies(B,n,u,p,q)
    o['q']=read(post(Q.double(),U),projection(B,n))
    a=o['test']
    info=dict(used=len(code.unique()),words=len(u),largest=int(n.max()),
              agree={k:float((v==a).double().mean()) for k,v in o.items()},
              unavailable=int((~t.isin(a,u)).sum()),err=check(B,n,q,a))
    L,Y=gl[ids],y.cuda()
    perms=[t.tensor(np.random.default_rng(v).permutation(len(ids)),device=G.device) for v in range(42,47)]
    def lists(S):
        return evaluate_lists(S,code,L,Y,j,perms)
    e=lists(B.T)
    r={k:e[:,Y,idx].mean(0).cpu() for k,idx in o.items()}
    r['dotprod']=lists(B@B.T)[:,Y,z].mean(0).cpu()
    r['cosprod']=lists(fn.normalize(B)@fn.normalize(B).T)[:,Y,closest].mean(0).cpu()
    # Use a zero row for unseen IDs. Also compare both directions on the active addresses.
    square=B.new_zeros(256,256)
    square[u]=B
    rev=lists(square[:,u])
    r['reverse']=rev[:,Y,a].mean(0).cpu()
    ac=u[(q@projection(B,n)[:,u]).argmax(1)]
    r['active']=e[:,Y,ac].mean(0).cpu()
    r['reverse_active']=rev[:,Y,ac].mean(0).cpu()
    r['soft']=real(s,code,L,Y,j,perms).mean(0).cpu()
    r['soft_q']=real(post(Q.double(),U)@B.T,code,L,Y,j,perms).mean(0).cpu()
    pi=perms[0]
    scores={}
    P=post(B0[ids],T)
    for i in range(0,len(Q),512):
        sl=slice(i,i+512)
        for k,d in [('fp',V[sl,0].cuda()@m.G[ids].T),('p376',post(Q[sl],T)@P.T),
                    ('clip',A[sl]@G[ids].T),('dense',q[sl]@X.T)]:
            scores.setdefault(k,[]).append(measure(d[:,pi],L[pi],Y[sl],j).cpu())
    r.update({k:t.cat(x).double() for k,x in scores.items()})
    print(info)
    return r,info


def summary(r,names,Y):
    return report(r,names,Y,'test',('fp','p376','clip','raw','diag','mass','old','dot','cosine','q','soft','dense'))


@t.inference_mode()
def run(j):
    V,m,A,G,Q,B,T=load_words(j)
    names,_,gl,_,Y=paths('sketchy_'+j)
    args=(j,V,m,A,G,Q,B,T,gl.cuda(),Y)
    ids=t.arange(len(G),device=G.device)
    r,c=evaluate(*args,ids,ids)
    out=dict(whole=summary(r,names,Y),index=[c])
    halves=t.tensor(np.random.default_rng(42).permutation(len(G)),device=G.device).chunk(2)
    a=[]
    for i in range(2):
        r,c=evaluate(*args,halves[i],halves[1-i])
        a.append(r)
        out['index'].append(c)
    out.update(transfer=summary({k:(v+a[1][k])/2 for k,v in a[0].items()},names,Y),
               device=t.cuda.get_device_name(),peak=t.cuda.max_memory_allocated())
    save('shared_table',j,out)


if __name__=='__main__':
    init()
    for j in '12':run(j)
    print('DONE')
