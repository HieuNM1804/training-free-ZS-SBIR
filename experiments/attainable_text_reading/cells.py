"""Distance from a unit sketch to the cone where one public noun wins."""
import numpy as np


def project_dual(b, gram):
    """Solve the positive-semidefinite dual by finite active-set least squares."""
    tol=2e-11
    active=[]
    lam=np.empty(0)
    residual=b.copy()
    for _ in range(160):
        add=int(np.argmax(residual))
        if residual[add] <= tol:
            return np.asarray(active,dtype=np.int64),lam,residual
        if add in active:
            raise ArithmeticError("An active constraint violates stationarity")
        active.append(add)
        lam=np.append(lam,0.)
        while active:
            reduced=gram[np.ix_(active,active)]
            candidate=np.linalg.lstsq(reduced,b[active],rcond=1e-13)[0]
            if (candidate>0).all():
                lam=candidate
                break
            leaving=(candidate<=0)&(lam-candidate>0)
            if not leaving.any():
                valid=candidate>0
                active=[j for j,k in zip(active,valid) if k]
                lam=lam[valid]
                continue
            step=np.min(lam[leaving]/(lam[leaving]-candidate[leaving]))
            lam=lam+step*(candidate-lam)
            valid=lam>1e-13
            active=[j for j,k in zip(active,valid) if k]
            lam=lam[valid]
        residual=b-gram[:,active]@lam if active else b.copy()
    raise ArithmeticError("The class-cell projection did not converge")


def cell_costs(source,anchors,support):
    sim=source@anchors.T
    global_gram=anchors@anchors.T
    cost=np.zeros(support.shape)
    lower=np.zeros(support.shape)
    gap=np.zeros(support.shape)
    active_count=np.zeros(support.shape,dtype=np.int16)
    max_violation=0.
    max_complementarity=0.
    for word in np.unique(support):
        rows,cols=np.where(support==word)
        # D has rows a_j - a_word. The Gram matrix below equals D D^T.
        dot=global_gram[word]
        gram=global_gram-dot[None,:]-dot[:,None]+dot[word]
        length=np.maximum(gram.diagonal(),0).copy()
        lengths=np.sqrt(length)
        keep=lengths>1e-9
        b=sim[rows]-sim[rows,word,None]
        distances=np.zeros_like(b)
        np.divide(np.maximum(b,0),lengths[None,:],out=distances,where=keep[None,:])
        competitor=distances.argmax(1)
        nearest=distances[np.arange(len(rows)),competitor]
        lower[rows,cols]=np.arcsin(nearest.clip(0,1))
        gap[rows,cols]=np.arcsin((b.max(1)/np.sqrt(2)).clip(0,1))
        # Projection onto the most violated normalized halfspace often satisfies all 601 conditions.
        one=np.divide(b[np.arange(len(rows)),competitor],length[competitor],
                      out=np.zeros(len(rows)),where=(nearest>0)&(length[competitor]>0))
        remainder=b-one[:,None]*gram[competitor]
        completed=remainder.max(1)<=2e-11
        cost[rows[completed],cols[completed]]=lower[rows[completed],cols[completed]]
        active_count[rows[completed],cols[completed]]=(nearest[completed]>0)
        if completed.any():
            max_violation=max(max_violation,float(remainder[completed].max()))
        for k in np.flatnonzero(~completed):
            ids,weights,residual=project_dual(b[k],gram)
            squared=float(weights@b[k,ids])
            assert -1e-12<=squared<1-1e-10 and np.all(weights>=0)
            cost[rows[k],cols[k]]=np.arcsin(np.sqrt(max(0.,squared)))
            active_count[rows[k],cols[k]]=len(ids)
            max_violation=max(max_violation,float(residual.max()))
            max_complementarity=max(max_complementarity,abs(float(weights@residual[ids])))
    assert np.all(cost+1e-9>=lower) and np.max(abs(cost[:,0]))<1e-9
    return dict(exact=cost,one_boundary=lower,raw_gap=gap,active_count=active_count), dict(
        max_feasibility_error=max_violation,max_complementarity_error=max_complementarity,
        multicondition_slots=int((active_count>1).sum()))
