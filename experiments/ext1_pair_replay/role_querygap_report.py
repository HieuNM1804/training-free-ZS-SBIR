from .role_gaprun_report import np,p,sha,d,summary

def report():
    r=np.load(d/'native_support.npz');src=r['s'];ids=r['g'][src];keep=np.bincount(src)[src]>1;y=ids[keep]
    for j,k in enumerate('bn'):
        f=np.load(d/('role_'+k+'querygap.npz'));m=f['a'];assert f['code']==sha(p.with_name('role_bquerygap.py'))
        assert f['ref']==sha(d/'native_support.npz') and f['ck']==r['ck'] and f['ev']==r['ev'] and f['dev']==str(j)
        assert m.shape==(3,14179,6) and np.isfinite(m).all() and (m>=0).all()
        np.testing.assert_array_equal(m[2,:,:2],r['BN'[j]][:,:2]);print(k,'full AP P100',np.round(100*m[:,:,:2].mean(1),5))
        L=1-m[:,keep,0];a=m[:,keep,2:].reshape(3,len(y),2,2)
        assert (a<=L[:,:,None,None]+1e-6).all()
        print('half delta',np.round(100*(a[:,:,0]-a[:,:,1]).mean(1),5))
        P,C=a.mean(2).transpose(2,0,1)
        X=np.stack([L-P,P-C,C],2);np.testing.assert_allclose(X.sum(2),L,atol=1e-9)
        print('original-only redraw-class class',np.round(100*X.mean(1),5))
        g=(np.unique(y)[:,None]==y)*1.;draw=np.random.default_rng(42).integers(len(g),size=(5000,len(g)))
        def est(t):
            a=t@g.T
            return np.column_stack((a.sum(1),a[:,draw].sum(2)))
        for title,stat in [('peer-conditional',est(P)/est(L)),('class-conditional',est(C)/est(L)),('peer above class',est(P-C)/est(L))]:
            for i,x in enumerate([*stat,stat[1]-stat[0],stat[2]-stat[1]]):print(title,i,np.round(100*np.array([x[0],*np.quantile(x[1:],[.025,.975])]),4))
        for z,l in enumerate(['attention','MLP']):
            summary(y,l+' AP',L[z]-L[z+1]);summary(y,l+' unique',X[z,:,0]-X[z+1,:,0]);summary(y,l+' repeated',P[z]-P[z+1]);summary(y,l+' class',C[z]-C[z+1])
if __name__=='__main__':report()
