"""Fixed gallery photo pairs and three independently scored rankings."""
from .role_photopairs_report import np,d,W,interval,ledger


def report():
    r=np.load(d/'native_support.npz');g,u,b,B=ledger('B');a,v,n,N=ledger('N')
    assert np.array_equal(a,g)
    key=np.stack((g,u[:,0],v[:,0]),1)
    group=np.unique(key,axis=0,return_inverse=True)[1].ravel()
    L,M=[np.load(d/('role_'+i+'leader.npz')) for i in 'bn']
    X,Y=[np.load(d/('role_'+i+'crosshub.npz')) for i in 'bn']
    c=np.array([X['B_cost'],Y['N_cost'],X['V_cost']])*100/len(r['s'])
    assert np.allclose(c[:2].sum(1).T,np.stack((B[:,1],N[:,1]),1))
    pre=lambda z:z[:,0]-z[:,1]
    for label,z in [('B',b),('N',n),('negEntropy',-r['Nge']),('W',L['Wgap']),
                    ('preB',pre(L['Bpre'])),('preN',pre(M['Npre']))]:
        order=np.lexsort((z,group));parts=np.split(order,1+np.flatnonzero(np.diff(group[order])))
        lo=np.concatenate([ii[:len(ii)//2] for ii in parts]);hi=np.concatenate([ii[::-1][:len(ii)//2] for ii in parts])
        ok=z[hi]>z[lo];hi=hi[ok];lo=lo[ok]
        assert np.array_equal(key[hi],key[lo]) and len(np.unique(np.r_[hi,lo]))==2*len(hi)
        print(label,len(hi),'ties',sum(~ok),'classes',np.unique(g[hi]).size)
        for tag,h in [('B',B),('N',N)]:
            print('positive',tag,interval(25*W@np.bincount(g[hi],h[hi,0]-h[lo,0],minlength=25)))
        x=c[:,:,hi]-c[:,:,lo]
        for tag,m in zip(('B','N','V','N-B','N-V'),[*x,x[1]-x[0],x[1]-x[2]]):
            by=np.array([np.bincount(g[hi],row,minlength=25) for row in m])
            assert np.allclose(np.diag(by),0) and np.isclose(m.sum(),by.sum())
            gal,query=by.sum(0),by.sum(1)
            print(tag,interval(25*W@gal),interval(25*W@query),'drop either minmax',np.round([m.sum()-t for t in [max(gal+query),min(gal+query)]],5))


if __name__=='__main__':report()
