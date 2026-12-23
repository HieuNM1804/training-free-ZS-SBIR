from .role_readspread_report import p,d,sha,np,W

def main():
    r=np.load(d/'native_support.npz');g=r['g'];s=r['s'];y=g[s];n=np.bincount(y)
    shifts=[]
    assert n.sum()==14179 and len(g)==17100
    def ci(key,x,wt):
        v=100*(W@x)/(W@wt)[:,None];lo,hi=np.quantile(v[1:],[.025,.975],axis=0)
        print(key,' '.join('%+.5f [%.5f, %.5f] %d/25'%row for row in zip(v[0],lo,hi,(x>0).sum(0))))
    for i,k in enumerate('bn'):
        name='role_'+k+'exwrite';f=d/(name+'.npz');v=np.load(f);x=v['ap'].astype(float)
        assert v['code']==sha(p.with_name(name+'.py')) and v['ev']==r['ev'] and v['ref']==sha(d/'native_support.npz')
        assert v['dev']==str(i) and v['wb']==sha(p.with_name('role_writebind.py')) and v['ck']==r['ck']
        assert v['check'].max()<5e-5 and v['mae'].max()<2.e-7 and v['maxerr'].max()<5e-5
        assert v['seed']==42
        assert v['body']==v['code'] and v['check'].shape==(1,5) and v['check'][0,2]==0
        shifts.append(v['shift']);assert np.isfinite(shifts[-1]).all() and shifts[-1].min()>0 and shifts[-1].max()<=2
        print('L2 quantiles F-A E-F',np.quantile(shifts[-1].astype(float),[.1,.5,.9],axis=0))
        print(name,sha(f),v['check'],v['maxerr'],v['mae']);assert np.max(abs(x[:,0,0]-r['BN'[i]][:,0]))<1e-5
        z=np.stack([x[y==j].sum(0) for j in range(25)])
        np.testing.assert_allclose(z,v['sums'][:,:,[0,2]],atol=1e-7,rtol=0)
        assert x.shape==(14179,3,2) and x.min()>=0 and x.max()<=1.000001
        A,U,V=v['sums'].transpose(1,0,2)
        for label,w in [('A',A),('F',U),('E',V),('F-A',U-A),('E-A',V-A),('E-F',V-U)]:ci(label,w,n)
        print('Upper bounds for a selector, AP with true labels. Not deployable.')
        for label,cols in [('AF',[0,1]),('AE',[0,2]),('AFE',[0,1,2]),('FE over F',[1,2])]:
            delta=x[:,cols,0].max(1)-x[:,cols[0],0]
            ci(label,np.bincount(y,weights=delta)[:,None],n)
        ci('abs E-F',np.bincount(y,weights=abs(x[:,2,0]-x[:,1,0]))[:,None],n)
        for j in (1,2):
            delta=x[:,j,0]-x[:,0,0]
            print('improved lost unchanged',int((delta>0).sum()),int((delta<0).sum()),int((delta==0).sum()))
    np.testing.assert_allclose(shifts[0],shifts[1],atol=2.e-6,rtol=0)
if __name__=='__main__':main()
