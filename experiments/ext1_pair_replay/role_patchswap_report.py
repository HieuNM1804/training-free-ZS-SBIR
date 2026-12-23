from .role_readspread_report import p,d,sha,np,W

def main():
    r=np.load(d/'native_support.npz');g=r['g'];s=r['s'];y=g[s];n=np.bincount(y)
    assert len(g)==17100 and n.sum()==14179
    for i,k in enumerate('bn'):
        name='role_'+k+'patchswap';f=d/(name+'.npz');v=np.load(f);x=v['values'].astype(float)
        assert v['code']==sha(p.with_name(name+'.py')) and v['base']==sha(d/'native_support.npz') and v['ev']==r['ev']
        assert v['dev']==str(i) and v['ck']==r['ck'] and v['check'].max()<5e-5 and v['err']<1e-5 and v['mae']<1e-7
        assert x.shape==(14179,15) and x.min()>=0
        D=v['donors'];assert np.array_equal(D[:,0],np.arange(len(y))) and np.all(y[D[:,1]]==y) and np.all(s[D[:,1]]!=s) and np.all(y[D[:,2]]!=y)
        assert np.array_equal(D,np.load(d/'role_bpatchswap.npz')['donors'])
        print(name,sha(f),v['check'],v['err'],v['mae']);assert np.all(x[:,0]==np.bincount(g)[y])
        raw=x[:,3:].reshape(-1,3,2,2);assert np.all(raw<=2*x[:,None,1:3,None])
        assert np.allclose(raw[:,0,0]/(2*x[:,1,None]),np.load(d/('role_'+k+'patchaxis.npz'))['values'][:,4:6],atol=1e-6)
        for j in (0,1):
            yes=x[:,1+j]>0;ym=y[yes];counts=np.bincount(ym,minlength=25)
            print('strict',j,'queries',yes.sum(),'coverage',100*(x[:,1+j]/x[:,0]).mean())
            def ci(key,z):
                a=np.bincount(ym,weights=z,minlength=25);b=100*(W@a)/(W@counts);lo,hi=np.quantile(b[1:],[.025,.975]);print(key,'%.5f [%.5f, %.5f]'%(b[0],lo,hi))
            for tag,t in [('near',raw.mean(-1)),('before',raw[:,:,:,0]),('after',raw[:,:,:,1])]:
                A,S,O=(t[yes,:,j]/(2*x[yes,1+j,None])).T
                for a,b in [('A',A),('S',S),('O',O),('A-S',A-S),('A-O',A-O),('S-O',S-O)]:ci(tag+' '+a,b)
if __name__=='__main__':main()
