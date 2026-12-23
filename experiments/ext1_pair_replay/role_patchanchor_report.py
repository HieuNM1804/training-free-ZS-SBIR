from .role_readspread_report import p,d,sha,np,W

def main():
    r=np.load(d/'native_support.npz');g=r['g'];s=r['s'];y=g[s];n=np.bincount(y)
    assert len(g)==17100 and n.sum()==14179
    for i,k in enumerate('bn'):
        name='role_'+k+'patchanchor';f=d/(name+'.npz');v=np.load(f);x=v['values'].astype(float).reshape(-1,3,3)
        assert v['code']==sha(p.with_name(name+'.py')) and v['base']==sha(d/'native_support.npz') and v['ev']==r['ev']
        assert v['dev']==str(i) and v['ck']==r['ck'] and v['check'].max()<5e-5 and v['err']<1e-5 and v['mae']<1e-7
        assert x.shape==(14179,3,3) and x.min()>=0 and x[:,:,0].min()>0
        D=v['donors'];old=np.load(d/('role_'+k+'patchswap.npz'));assert np.array_equal(D[:,:2],old['donors'][:,:2]) and np.all(y[D]==y[:,None]) and np.all(np.diff(np.sort(s[D],axis=1),axis=1)>0)
        assert np.array_equal(D,np.load(d/'role_bpatchanchor.npz')['donors'])
        z=old['values'].astype(float);assert np.array_equal(x[:,0,0],z[:,1]) and np.array_equal(x[:,0,1:],z[:,[3,7]]+z[:,[4,8]])
        print(name,sha(f),v['check'],v['err'],v['mae'])
        def ci(key,z):
            a=np.bincount(y,weights=z);b=100*(W@a)/(W@n);lo,hi=np.quantile(b[1:],[.025,.975]);print(key,'%.5f [%.5f, %.5f]'%(b[0],lo,hi))
        scores=x[:,:,1:]/(4*x[:,:,0,None]);assert scores.max()<=1
        for j,tag in enumerate('AST'):
            A,S=scores[:,j].T
            for l,h in [('A',A),('S',S),('A-S',A-S)]:ci(tag+' '+l,h)
        z=scores[:,:,0]-scores[:,:,1]
        ci('balanced',(z[:,0]+z[:,1])/2);ci('selection',(z[:,0]-z[:,1])/2)
if __name__=='__main__':main()
