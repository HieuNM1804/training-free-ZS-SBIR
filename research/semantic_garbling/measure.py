import numpy as np

def distances(counts):
    assert (counts>=0).all() and (counts.sum(1)>0).all()
    p=counts/counts.sum(1,keepdims=True)
    tv=.5*np.abs(p[:,None]-p[None,:]).sum(-1)
    overlap=1-np.minimum(p[:,None],p[None,:]).sum(-1)
    error=float(np.abs(tv-overlap).max());assert error<1e-12
    assert np.array_equal(tv,tv.T) and np.all(np.diag(tv)==0)
    return tv,error

def summarize(deltas,classes):
    n=len(classes);ix=np.triu_indices(n,1);values=deltas[:,ix[0],ix[1]]
    lower=values.min(0);upper=values.max(0);tol=1e-12
    pos=lower>tol;neg=upper<-tol
    def examples(margins,mask):
        ids=np.flatnonzero(mask);ids=ids[np.argsort(margins[ids])[::-1]][:5]
        return [dict(classes=[classes[ix[0][i]],classes[ix[1][i]]],minimum_signed_margin=float(margins[i]),all_half_differences=values[:,i].tolist()) for i in ids]
    return dict(class_pairs=len(lower),positive_in_all_halves=int(pos.sum()),negative_in_all_halves=int(neg.sum()),half_positive_counts=(values>tol).sum(1).tolist(),half_negative_counts=(values<-tol).sum(1).tolist(),positive_examples=examples(lower,pos),reverse_examples=examples(-upper,neg),largest_replicated_positive_margin=float(max(lower.max(),0)),largest_replicated_reverse_margin=float(max((-upper).max(),0)),numerical_tolerance=tol)

def fixture():
    rng=np.random.default_rng(42);p=rng.random((7,11));p/=p.sum(1,keepdims=True)
    kernel=rng.random((11,5));kernel/=kernel.sum(1,keepdims=True)
    before,e1=distances(p);after,e2=distances(p@kernel)
    excess=float((after-before).max());assert excess<1e-12
    a=np.array([[1.,0.],[.8,.2],[0.,1.]])
    b=np.array([[1.,0.],[0.,1.],[.2,.8]])
    ad,_=distances(a);bd,_=distances(b);delta=bd-ad
    assert delta[0,1]>.79 and delta[1,2]<-.59
    return dict(stochastic_contraction_excess=excess,independent_tv_error=max(e1,e2),bidirectional_fixture_differences=[float(delta[0,1]),float(delta[1,2])])
