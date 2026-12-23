"""Compress the evidence for paired versus independent visual word reports into two discrete alphabets."""

from dataclasses import dataclass

import numpy as np
import torch


def paired_and_independent(left, right):
    """Average paired and exact different-image word laws over observation orientations."""
    if len(left)!=len(right) or not left:
        raise ValueError("Each observation orientation requires both readers")
    n=len(left[0])
    if n<2:
        raise ValueError("At least two reference images are required")
    pos=0.
    neg=0.
    for source,target in zip(left,right,strict=True):
        if len(source)!=n or len(target)!=n:
            raise ValueError("Mismatched number of paired photos")
        a=source.double()
        b=target.double()
        a=a/a.sum(1,keepdim=True)
        b=b/b.sum(1,keepdim=True)
        pairs=a.T@b
        pos=pos+pairs/n
        neg=neg+(a.sum(0)[:,None]*b.sum(0)[None,:]-pairs)/(n*(n-1))
    pos=pos/len(left)
    neg=neg/len(left)
    if neg.min().item() < -1e-13:
        raise ValueError("Negative exposure in the different-image control")
    return pos.cpu().numpy(),neg.clamp_min(0.).cpu().numpy()


def condition_on_reports(pos,neg,allow):
    positive=np.where(allow,pos,0.)
    negative=np.where(allow,neg,0.)
    if positive.sum()<=0 or negative.sum()<=0:
        raise ValueError("No eligible word pair has posterior mass")
    return positive/positive.sum(),negative/negative.sum()


def kl_terms(x,y):
    safe_x=np.maximum(x,1e-300)
    safe_y=np.maximum(y,1e-300)
    return x*(np.log(safe_x)-np.log(safe_y))


def sum_by_group(rows,groups,k):
    out=np.zeros((k,rows.shape[1]),dtype=np.float64)
    np.add.at(out,groups,rows)
    return out


def discretize(points,k,seed):
    """Deterministic k-means++ start for the discrete search and the text-only control."""
    points=np.asarray(points,dtype=np.float64)
    if k>len(points):
        raise ValueError("More symbols than public words")
    rng=np.random.default_rng(seed)
    norm=np.einsum("ij,ij->i",points,points)
    indices=[int(rng.integers(len(points)))]
    best=np.full(len(points),np.inf)
    for _ in range(1,k):
        c=points[indices[-1]]
        best=np.minimum(best,np.maximum(norm+np.dot(c,c)-2*(points@c),0.))
        best[indices]=0.
        if best.sum()==0:
            chosen=next(j for j in range(len(points)) if j not in indices)
        else:
            chosen=int(rng.choice(len(points),p=best/best.sum()))
        indices.append(chosen)
    centers=points[indices].copy()
    assignment=np.full(len(points),-1,np.int64)
    for _ in range(60):
        distance=norm[:,None]+(centers*centers).sum(1)[None,:]-2*(points@centers.T)
        updated=np.argmin(distance,axis=1)
        sizes=np.bincount(updated,minlength=k)
        for empty in np.flatnonzero(sizes==0):
            loss=distance[np.arange(len(points)),updated]
            movable=np.flatnonzero(sizes[updated]>1)
            donor=movable[np.argmax(loss[movable])]
            sizes[updated[donor]]-=1
            updated[donor]=empty
            sizes[empty]+=1
        if np.array_equal(assignment,updated):
            break
        assignment=updated
        centers=sum_by_group(points,assignment,k)/sizes[:,None]
    return assignment


def update_axis(pos,neg,assignment,other,k,permutation):
    atoms=sum_by_group(pos.T,other,k).T
    exposure=sum_by_group(neg.T,other,k).T
    counts=np.bincount(assignment,minlength=k)
    numerator=sum_by_group(atoms,assignment,k)
    denominator=sum_by_group(exposure,assignment,k)
    value=kl_terms(numerator,denominator).sum(1)
    moves=0
    for i in permutation:
        source=assignment[i]
        if counts[source]==1:
            continue
        a,b=atoms[i],exposure[i]
        left=np.maximum(numerator[source]-a,0.)
        rest=np.maximum(denominator[source]-b,0.)
        v_left=kl_terms(left,rest).sum()
        v_added=kl_terms(numerator+a,denominator+b).sum(1)
        gain=v_left-value[source]+v_added-value
        gain[source]=0.
        dest=int(gain.argmax())
        if gain[dest]<=1e-14:
            continue
        numerator[source],denominator[source],value[source]=left,rest,v_left
        numerator[dest]+=a
        denominator[dest]+=b
        value[dest]=v_added[dest]
        assignment[i]=dest
        counts[source]-=1
        counts[dest]+=1
        moves+=1
    return moves


def block_table(matrix,rows,cols,k):
    return sum_by_group(sum_by_group(matrix,rows,k).T,cols,k).T


@dataclass
class LexicalCode:
    numerator: np.ndarray
    null: np.ndarray
    source_code: np.ndarray
    target_code: np.ndarray
    retained_kl: float
    full_kl: float
    objective_history: list


def fit_code(pos,neg,k,seed=42,initial=None,optimize=True):
    """Maximize retained KL by a monotone discrete coordinate search over word assignments."""
    if pos.shape!=neg.shape or not np.isclose(pos.sum(),1.) or not np.isclose(neg.sum(),1.):
        raise ValueError("The null and positive tables must be probability distributions on the same support")
    if np.any((pos>0)&(neg<=0)):
        raise ValueError("The paired law has support outside the independent control")
    if initial is None:
        scale=np.sqrt(neg.sum(1)[:,None]*neg.sum(0)[None,:])
        centered=(pos-neg)/np.maximum(scale,1e-300)
        left,singular,right=np.linalg.svd(centered,full_matrices=False)
        rank=min(k,len(singular))
        weights=np.sqrt(np.maximum(singular[:rank],0))
        rows=discretize(left[:,:rank]*weights,k,seed)
        cols=discretize(right[:rank].T*weights,k,seed+1)
    else:
        rows,cols=(np.array(v,dtype=np.int64,copy=True) for v in initial)
    def objective():
        return float(kl_terms(block_table(pos,rows,cols,k),block_table(neg,rows,cols,k)).sum())
    history=[objective()]
    rng=np.random.default_rng(seed)
    if optimize:
        for _ in range(40):
            moved=update_axis(pos,neg,rows,cols,k,rng.permutation(len(rows)))
            moved+=update_axis(pos.T,neg.T,cols,rows,k,rng.permutation(len(cols)))
            value=objective()
            if value+1e-11<history[-1]:
                raise ValueError("A discrete update decreased the retained divergence")
            history.append(value)
            if moved==0 or value-history[-2]<1e-11:
                break
    block_p=block_table(pos,rows,cols,k)
    block_n=block_table(neg,rows,cols,k)
    ratio=np.divide(block_p,block_n,out=np.ones_like(block_p),where=block_n>0)
    expanded=neg*ratio[rows[:,None],cols[None,:]]
    lost=float(kl_terms(pos,expanded).sum())
    total=float(kl_terms(pos,neg).sum())
    if abs(lost+history[-1]-total)>1e-9 or abs(expanded.sum()-1)>1e-10:
        raise ValueError("The conditional divergence identity failed")
    return LexicalCode(expanded,neg,rows,cols,history[-1],total,history)


def rank_likelihood(source_evidence,target_evidence,positive,negative,cancel_null=True):
    """Marginal evidence for the paired hypothesis against unrelated reports."""
    s=source_evidence.double()
    t=target_evidence.double()
    first=s@positive@t.T
    if not cancel_null:
        return first
    null=s@negative@t.T
    if torch.any(null<=0):
        raise ValueError("Query and photo have no possible independent word reports")
    return first/null
