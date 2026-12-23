"""Within-source late residual projections for Ext-1, normalized at the output."""
from .role_readspread_report import p,d,np,sha,W

def main():
    r=np.load(d/'native_support.npz');ref=d/'role_nidloss.npz';l=np.load(ref);g=r['g'];s=r['s'];a=l['a'];b=l['b']
    ids,ix,cnt=np.unique(s[a],return_index=True,return_counts=True);y=g[ids];assert np.array_equal(s[a],s[b]) and (np.diff(s[a])>=0).all()
    den=W@np.bincount(y,minlength=25)
    def out(name,v):print(name,np.round([v[0],*np.quantile(v[1:],[.025,.975])],5))
    for i,k in enumerate('bn'):
        f=d/f'role_{k}idpath.npz';v=np.load(f);print(k,sha(f),v['err'],v['err2'])
        assert v['ref']==sha(ref) and v['code']==sha(p.with_name('role_bidpath.py')) and v['err']<1e-5 and v['err2']<1e-5
        assert v['states']==np.load(d/'role_b1trace.npz')['states'] and v['ck']==r['ck'] and v['dev']==str(i)
        x=v['x'].astype(float);assert x.shape==(35852,4,9)
        if i:np.testing.assert_array_equal(x[:,2:],old)
        old=x[:,2:];z=np.add.reduceat(x,ix,axis=0)/cnt[:,None,None]
        avg=np.stack([z[y==j].sum(0) for j in range(25)])
        m=((W@avg.reshape(25,-1))/den[:,None]).reshape(-1,4,9);tot=m.sum(-1)
        assert np.min(tot[:,:3])>0
        print('cosines by write x100');print(np.round(100*m[0],5))
        ratio=m[:,:,7]/tot
        for h,n in enumerate(['error','class','useful','instance']):
            out(n+' total x100',tot[:,h]*100);out(n+' A12 x100',m[:,h,7]*100)
            if h!=3:out(n+' A12 share',ratio[:,h]*100)
        out('error minus half',100*(ratio[:,0]-.5));out('error minus useful',100*(ratio[:,0]-ratio[:,2]))
if __name__=='__main__':main()
