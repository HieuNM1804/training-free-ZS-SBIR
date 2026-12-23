from .role_gaprun_report import np,p,sha,d,summary

def report():
    r=np.load(d/'native_support.npz');y=r['g'][r['s']];g=(np.unique(y)[:,None]==y)*1.
    h=np.random.default_rng(42).integers(25,size=(5000,25));codes=np.arange(64)
    def ratio(x,w):
        z=g@np.stack([x,w],1);a=z[h].sum(1);v=a[:,0]/a[:,1]
        return np.round(100*np.array([x.sum()/w.sum(),*np.quantile(v,[.025,.975])]),4)
    for j,k in enumerate('bn'):
        f=np.load(d/('role_'+k+'timeanchor.npz'));m=f['a'];assert f['code']==sha(p.with_name('role_btimeanchor.py'))
        assert f['ref']==sha(d/'native_support.npz') and f['ck']==r['ck'] and f['ev']==r['ev']
        z=m[:,64:128]*((codes&2)>0);loss=z.sum(1);np.testing.assert_allclose(loss,1-r['BN'[j]][:,0],atol=1e-6)
        print(k,'points CI95 positive classes and fraction of AP loss')
        always=z[:,63];end=z[:,(codes&42)==42].sum(1);alone=z[:,2]
        onlyfinal=z[:,(codes&42)==2].sum(1);rest=loss-end-onlyfinal
        for key,x in [('all six wrong',always),('all final wrong with an early rescue',end-always),('one other final wrong',rest),('only this final wrong and also wrong early somewhere',onlyfinal-alone),('only this final wrong among six',alone)]:
            assert x.min()>-1e-9;summary(y,key,x);print('fraction',ratio(x,loss))
        print('all six as fraction of shared final loss',ratio(always,end))
        summary(y,'majority shared final',always-.5*end)
        n=g.sum(1);a=g@always;b=g@end
        assert np.all(b>0)
        drop=(a.sum()-a)/(b.sum()-b)
        print('drop one class min max',np.round(100*np.array([drop.min(),drop.max()]),4))
        print('ratio after equal class weighting',ratio(always/(g.T@n),end/(g.T@n)))
        print('mean ratio over classes',np.round(100*np.mean(a/b),4),'classes above half',np.sum(a/b>.5))
        np.testing.assert_allclose(always+end-always+rest+onlyfinal-alone+alone,loss,atol=1e-9)
        assert np.max(np.abs(loss-(1-r['BN'[j]][:,0])))<1e-6
if __name__=='__main__':report()
