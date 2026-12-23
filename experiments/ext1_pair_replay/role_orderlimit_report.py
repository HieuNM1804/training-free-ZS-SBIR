"""Ext-1. Oracle limits on changing the sketch only, frozen photo readout."""
from .role_tailrank_report import np,d,data,summary
from .role_b1spectrum_report import read


def grouped(delta,code):
    _,i=np.unique(code,return_inverse=True)
    i=i.ravel()
    sums=np.stack([np.bincount(i,weights=x) for x in delta])
    gain=delta[sums.argmax(0)[i],np.arange(len(i))]
    j=np.argsort(i,kind='stable')
    start=np.r_[0,np.flatnonzero(np.diff(i[j]))+1]
    direct=np.add.reduceat(delta[:,j],start,axis=1).max(0).sum()
    np.testing.assert_allclose(gain.sum(),direct,atol=1e-9,rtol=0)
    return gain


def report():
    y,_,q,_,_,_=data('B',True)
    r=np.load(d/'native_support.npz')
    np.testing.assert_array_equal(y,r['g'][r['s']])
    tops=[q[:,0].astype(np.int64),r['Wqt'].astype(np.int64)]
    agree=tops[0]==tops[1]
    assert agree.sum()==np.load(d/'role_b1channel.npz')['feat'].sum(0)[-1]
    A=np.concatenate([read('role_b1spectrum'+('_w' if i else ''),i)[1] for i in (0,1)],1).astype(float)
    for mask in [agree,~agree]:
        print('observed n, B1, W0, contribution to overall gain',mask.sum(),
              100*A[0,0,mask].mean(),100*A[3,3,mask].mean(),100*(A[3,3]-A[0,0])[mask].sum()/len(y))
        summary(y,'observed gap',np.where(mask,A[3,3]-A[0,0],np.nan))
    for n,k in enumerate('BW'):
        j=3*n
        X=A[:,j]
        np.testing.assert_array_equal(X[j],r[k][:,0])
        delta=X-X[j]
        best=delta.max(0)
        print(k,'fixed mAP',100*X.mean(1),'best fixed',100*X.mean(1).max())
        levels=delta[[j,j^1]].max(0)
        for title,gain in [('order',delta[[j,j^2]].max(0)),('levels',levels),
                ('both',delta[[j,j^3]].max(0)),('single',delta[[j,j^1,j^2]].max(0)),
                ('keep-top',np.where(agree,best,levels)),('all',best),('agree part',best*agree),
                ('disagree part',best*~agree),('bit',grouped(delta,agree)),
                ('original',grouped(delta,tops[n])),('pair',grouped(delta,601*tops[0]+tops[1]))]:
            assert gain.sum()>=-1e-10 and (gain<=best).all()
            summary(y,k+' '+title,gain)


if __name__=='__main__':
    report()
