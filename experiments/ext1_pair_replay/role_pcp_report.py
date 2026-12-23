from .role_readspread_report import p,d,sha,np,W

def main():
    r=np.load(d/'native_support.npz');g=r['g'];s=r['s'];y=g[s];n=np.bincount(y)
    angles=[]
    assert n.sum()==14179 and len(g)==17100
    def ci(key,x,wt):
        v=100*(W@x)/(W@wt)[:,None];lo,hi=np.quantile(v[1:],[.025,.975],axis=0)
        print(key,' '.join('%+.5f [%.5f, %.5f] %d/25'%row for row in zip(v[0],lo,hi,(x>0).sum(0))))
    for i,k in enumerate('bn'):
        name='role_'+k+'pcp';f=d/(name+'.npz');v=np.load(f);x=v['ap'].astype(float)
        assert v['code']==sha(p.with_name(name+'.py')) and v['ev']==r['ev'] and v['ref']==sha(d/'native_support.npz')
        assert v['dev']==str(i) and v['wb']==sha(p.with_name('role_writebind.py')) and v['ck']==r['ck']
        assert v['check'].max()<5e-5 and v['mae'].max()<2.e-7 and v['maxerr'].max()<5e-5
        assert v['read']==sha(p.with_name('role_bpatchanchor.py')) and v['seed']==42
        assert v['body']==v['code'] and v['check'][0,2:].max()<1.e-9
        angles.append(v['cos']);assert np.isfinite(angles[-1]).all() and angles[-1].min()>0 and angles[-1].max()<=1
        print('angle quantiles',np.quantile(np.degrees(np.arccos(angles[-1].astype(float))),[.1,.5,.9]))
        print(name,sha(f),v['check'],v['maxerr'],v['mae']);assert np.max(abs(x[:,0,0]-r['BN'[i]][:,0]))<1e-5
        z=np.stack([x[y==j].sum(0) for j in range(25)])
        np.testing.assert_allclose(z,v['sums'][:,:,[0,2]],atol=1e-7,rtol=0)
        assert x.shape==(14179,3,2) and x.min()>=0 and x.max()<=1.000001
        A,U,V=v['sums'].transpose(1,0,2)
        for label,w in [('A',A),('U',U),('V',V),('U-A',U-A),('V-A',V-A),('U-V',U-V)]:ci(label,w,n)
        print('Upper bounds for a selector, AP with true labels. Not deployable.')
        for label,cols in [('QU',[0,1]),('QUV',[0,1,2])]:
            delta=x[:,cols,0].max(1)-x[:,0,0]
            ci(label,np.bincount(y,weights=delta)[:,None],n)
        for j in (1,2):
            delta=x[:,j,0]-x[:,0,0]
            print('improved lost unchanged',int((delta>0).sum()),int((delta<0).sum()),int((delta==0).sum()))
    np.testing.assert_allclose(angles[0],angles[1],atol=2.e-6,rtol=0)
if __name__=='__main__':main()
