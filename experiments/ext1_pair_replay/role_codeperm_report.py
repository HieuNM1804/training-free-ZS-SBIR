"""Label-assisted bound for renaming a code. No retrieval or saved map."""
from .role_codetransfer_report import codes,csr_matrix,np,estimates
from scipy.optimize import linear_sum_assignment


def contrast(x,z,y,w):
    n=len(y);m=n//25
    assert (np.bincount(y)==m).all()
    pool=csr_matrix((np.ones(n),(y,np.arange(n))),shape=(25,n))
    mat=((pool@x)@(pool@z).T).toarray()/(m*m)
    same=np.bincount(y,np.asarray(x.multiply(z).sum(1)).ravel())/m
    pos=(m*mat.diagonal()-same)/(m-1)
    np.fill_diagonal(mat,0.)
    return w@pos-((w@mat)*w).sum(1)/(1-(w*w).sum(1))


def upper(q,g,y):
    n,L=q.shape;m=n//25
    assert (np.bincount(y)==m).all()
    pool=csr_matrix((np.ones(n),(y,np.arange(n))),shape=(25,n))
    # Include every active ID and enough inactive IDs to unmatch both sides.
    # An assignment can use at most |u| + |v| rows/columns with active ends.
    u,v=np.unique(q.indices),np.unique(g.indices)
    ids=np.union1d(u,v);rest=np.setdiff1d(np.arange(L),ids)
    ids=np.r_[ids,rest[:len(u)+len(v)-len(ids)]]
    x,z=q[:,ids],g[:,ids];a,b=pool@x,pool@z
    pos=a.T@b
    mat=(pos-x.T@z).toarray()/(n*(m-1))
    mat-=(np.outer(np.asarray(a.sum(0)).ravel(),np.asarray(b.sum(0)).ravel())-pos.toarray())/(n*(n-m))
    i,j=linear_sum_assignment(mat,maximize=True)
    p=np.arange(L);p[ids[i]]=ids[j]
    # Restore fixed points for every name absent in both domains where possible.
    h=np.setdiff1d(ids,np.union1d(u,v));inv=np.argsort(p)
    for t in h:
        if p[t]!=t and (inv[t] not in u or p[t] not in v):
            src,dst=inv[t],p[t]; p[src]=dst;inv[dst]=src;p[t]=inv[t]=t
    assert np.array_equal(np.sort(p),np.arange(L))
    w=np.full((1,25),.04)
    assert abs(mat.trace()-contrast(q,g,y,w)[0])<1e-10
    assert abs(mat[i,j].sum()-contrast(q,g[:,p],y,w)[0])<1e-10
    assert mat[i,j].sum()>=mat.trace()-1e-10
    return p


def report():
    W=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,[.04]*25,5000)])/25
    for k in 'bn':
        for width in (1,2):
            q,g,y=codes(k,width);a,b,c=[estimates(x,z,y,W)[0] for x,z in [(q,q),(g,g),(q,g)]]
            assert np.allclose(contrast(q,g,y,W),c)
            rem=np.sqrt(a*b)-c
            p=upper(q,g,y);delta=contrast(q,g[:,p],y,W)-c
            print(k,width,'C C* R delta percent',np.round(100*np.array([c[0],c[0]+delta[0],rem[0],delta[0],delta[0]/rem[0]]),5))
            rng=np.random.default_rng(42)
            half=np.concatenate([rng.permutation(np.flatnonzero(y==j))[:50] for j in range(25)])
            other=np.setdiff1d(np.arange(len(y)),half)
            diff=[]
            for ref,ev in ((half,other),(other,half)):
                z=upper(q[ref],g[ref],y[ref]);v=contrast(q[ev],g[ev][:,z],y[ev],W)-contrast(q[ev],g[ev],y[ev],W)
                diff.append(v)
            t=(diff[0]+diff[1])/2
            print('cross %.5f %.5f average %.5f [%.5f,%.5f]'%(100*diff[0][0],100*diff[1][0],100*t[0],*np.quantile(t[1:]*100,[.025,.975])))

if __name__=='__main__':report()
