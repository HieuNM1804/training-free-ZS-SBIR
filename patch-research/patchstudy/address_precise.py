"""Map one independent sketch to a single precomputed order."""
from two_word import post,init,save,paths,measure,np,t,load_words,assess
from lexical_transfer import make,interval
from self_naming import report


def normalize_rows(A):
    return A/A.norm(dim=1,keepdim=True).clamp_min(1e-27)


def columns(x):
    return x/x.norm(dim=0,keepdim=True).clamp_min(1e-27)


def read(q,C):
    a=(q@C).argmax(1)
    assert a.max()<256
    return a.byte().long()


def table(M,L,Y,j,seed):
    perm=t.tensor(np.random.default_rng(seed).permutation(len(L)),device=L.device)
    classes=Y.unique()
    assert t.equal(classes,t.arange(len(classes),device=Y.device))
    x=M.T[:,perm].contiguous()
    evals=t.stack([measure(x,L[perm],c.expand(len(x)),j) for c in classes])
    return evals


def diagnostics(M,q,choices):
    target=q@M.T
    target=normalize_rows(target-target.mean(1,keepdim=True))
    basis=columns(M-M.mean(0))
    sim=target@basis
    top=sim.max(1).values
    actual=sim.gather(1,choices['chosen'][:,None]).squeeze(1)
    print('max err',float((top-actual).max()))
    assert (top-actual).max()<1e-8
    return dict(max_gap=float((top-actual).max()),corr=actual.quantile(t.tensor([.1,.5,.9],device=q.device,dtype=q.dtype)).tolist())


@t.inference_mode()
def run(j):
    V,m,A,G,Q,B,T=load_words(j)
    p,F,W=make(G,T)
    del p,W
    sel=F.mean(0).argsort(descending=True,stable=True)[:256]
    M=F[:,sel].double().contiguous()
    Z=M-M.mean(0)
    C=Z.T@columns(Z)
    q=post(Q.double(),T[sel].double())
    choices=dict(chosen=read(q,C),raw=q.argmax(1),mass=(q*M.mean(0)).argmax(1),
                 diag=(q*Z.norm(dim=0)).argmax(1),uncentered=read(q,M.T@columns(M)),
                 full=read(post(Q.double(),T.double()),F.double().T@columns(Z)))
    for k,a in choices.items():assert t.equal(a,a.byte().long())
    out=diagnostics(M,q,choices)
    out.update(overlap={k:float((a==choices['chosen']).float().mean()) for k,a in choices.items()},
        distinct={k:len(a.unique()) for k,a in choices.items()},device=t.cuda.get_device_name())
    names,_,gl,_,Y=paths('sketchy_'+j)
    L=gl.cuda()
    perm=t.tensor(np.random.default_rng(42).permutation(len(G)),device=L.device)
    z=post(B,T)
    rows={}
    for i in range(0,len(Q),512):
        sl=slice(i,i+512)
        qs=post(Q[sl],T)
        for k,s in [('fp',V[sl,0].cuda()@m.G.T),('qg',qs@F.T),('p376',qs@z.T),('dense',q[sl]@M.T)]:
            rows.setdefault(k,[]).append(measure(s[:,perm],L[perm],Y[sl].cuda(),j).cpu())
    rows={k:t.cat(v).double() for k,v in rows.items()}
    for seed in (42,43):
        e=table(M,L,Y.cuda(),j,seed)
        for k,a in choices.items():
            rows[k+('_43' if seed==43 else '')]=e[Y.cuda(),a].cpu().double()
        best=e[:,:,0].argmax(1)
        rows['ceiling'+('_43' if seed==43 else '')]=e[Y.cuda(),best[Y.cuda()]].cpu().double()
    out.update(report(rows,names,Y,'chosen',('fp','p376','qg','dense','raw','mass','diag','ceiling')))
    out.update(peak=t.cuda.max_memory_allocated(),n=len(G),sketches=len(Q))
    print(out['corr'],out['distinct'])
    save('address_precise',j,out)


if __name__=='__main__':
    init()
    for j in '12':run(j)
    print('DONE')
