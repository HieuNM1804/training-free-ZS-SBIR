from .role_readspread_report import p,d,sha,np,W

def main():
    r=np.load(d/'native_support.npz');g=r['g'];s=r['s'];y=g[s];n=np.bincount(y)
    u=np.load(d/'role_bmated.npz')['V20'][:,0]
    assert n.sum()==14179 and len(g)==17100
    def ci(key,x,wt):
        v=100*(W@x)/(W@wt)[:,None];lo,hi=np.quantile(v[1:],[.025,.975],axis=0)
        print(key,' '.join('%+.5f [%.5f, %.5f] %d/25'%row for row in zip(v[0],lo,hi,(x>0).sum(0))))
    for i,k in enumerate('bn'):
        name='role_'+k+'patchwrite';f=d/(name+'.npz');v=np.load(f);x=v['ap'].astype(float)
        assert v['code']==sha(p.with_name(name+'.py')) and v['ev']==r['ev'] and v['ref']==sha(d/'native_support.npz')
        assert v['dev']==str(i) and v['wb']==sha(p.with_name('role_writebind.py')) and v['ck']==r['ck']
        assert v['check'].max()<5e-5 and v['mae'].max()<2.e-7 and v['maxerr'].max()<5e-5
        print(name,sha(f),v['check'],v['maxerr'],v['mae']);assert np.max(abs(x[:,0,0]-r['BN'[i]][:,0]))<1e-5
        z=np.stack([x[y==j].sum(0) for j in range(25)])
        np.testing.assert_allclose(z,v['sums'][:,:,[0,2]],atol=1e-7,rtol=0)
        A,M,D,F=z.transpose(1,0,2)
        for label,w in [('A',A),('M',M),('D',D),('F',F),('M-A',M-A),('M-D',M-D),('M-F',M-F),('interaction',A-M-D+F)]:ci(label,w,n)
        a=[];ys=[];count=0;change=x[:,1]-x[:,0]
        for j in np.unique(s):
            ix=np.where(s==j)[0];h,t=np.where(u[ix,None]>u[ix][None,:])
            if not len(h):continue
            a.append(change[ix[np.array([h,t])]].mean(1));ys.append(g[j]);count+=len(h)
        assert (len(a),count)==(2499,35852)
        a=np.array(a);ys=np.array(ys)
        E,H=np.array([a[ys==j].mean(0) for j in range(25)]).transpose(1,0,2)
        for key,x in [('easy',E),('hard',H),('gap',E-H)]:ci(key,x,np.ones(25))
if __name__=='__main__':main()
