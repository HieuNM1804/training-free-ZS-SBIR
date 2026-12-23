"""Ext-1 paired dependence on identical spelling groups, from cached AP."""
from .role_tailrank_report import np,d,data,summary,lower

def report():
    y,_,q,ids,size,a=data('B',True);s=np.flatnonzero(ids>=0);t=ids[y];ok=t>=0
    ix=np.arange(len(y));r=np.load(d/'native_support.npz');w=np.load(d/'role_bwritepredict.npz')
    D=r['W'][:,0].astype(float)-r['B'][:,0];groups=[];rows=[];S=[];allx=[]
    for seed in ('43','44'):
        g=np.random.default_rng(int(seed)).permutation(601)%16;groups.append(g)
        b,u=a['B'+seed],a['W'+seed];assert np.abs(u[:,0]-r['W'][:,0]).mean()<1e-5
        z=np.bincount(g);S.append(z[g[ids[s]]]);m=z[:,None]==z;np.fill_diagonal(m,False)
        h=g[t];A=np.stack([b[:,1:],u[:,1:17],u[:,17:]])
        X=A@(m/m.sum(1,keepdims=True)).T-A;v=X[:,ix,h]
        rows.append(np.stack([v[0],v[1],v[1]-v[0],v[2]-v[0],v[1]-v[2],A[1,ix,h]-A[0,ix,h]]))
        allx.append(np.stack([(X[1]-X[0])[y==c].sum(0)[g[ids[s]]] for c in s]))
        summary(y,seed,np.where(ok,rows[-1][2],np.nan))
    R=np.mean(rows,0);deep=ok.copy()
    for k in 'BW':deep&=lower([w[k+i][:,:,0] for i in ('43','44')],groups,t)>10
    top=ok&(t==q[:,0])&(t==r['Wqt']);U=R[2];assert len(s)==18
    summary(y,'missing',np.where(~ok,D,np.nan));summary(y,'padded',U*ok)
    for name,f in [('present',ok),('deep',deep),('top',top)]:
        for j,x in zip(['base','B','W','W-B','renorm-B','W-renorm','deleted'],[D,*R]):
            summary(y,name+' '+j,np.where(f,x,np.nan))
    print('loo',np.round(100*np.quantile([U[ok&(y!=c)].mean() for c in s],[0,1]),5))
    M=np.mean(allx,0);assert np.isclose(M.trace(),U[ok].sum())
    rng=np.random.default_rng(42);perm=np.tile(np.arange(len(s)),(5000,1))
    for sign in np.unique(S,axis=1).T:
        h=(np.array(S)==sign[:,None]).all(0);perm[:,h]=rng.permuted(perm[:,h],axis=1)
    null=M[np.arange(len(s)),perm].sum(1)
    print('p',(1+sum(null>=M.trace()-1e-9))/5001,'null',np.quantile(null*100/ok.sum(),[.025,.975]))
if __name__=='__main__':report()
