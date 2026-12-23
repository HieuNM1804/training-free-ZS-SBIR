"""Post-score diagnostics on fixed rank omissions. No labels enter the GPU selector."""
from .role_tailpeak_report import np,d,data,p,sha,summary,replay


def compare(A,C,P,I,T):
    # Score column zero contains baseline AP. Dropping rank r uses column r.
    n=len(T);assert A.shape==(n,34) and C.shape==(n,34,2)
    assert (C[:,:,0]<=A).all() and (A<=C[:,:,1]).all() and (C>=0).all() and (C<=1).all()
    assert I.shape==P.shape==(n,33) and (P[:,:-1]>=P[:,1:]).all()
    assert (np.diff(np.sort(I,axis=1),axis=1)>0).all() and I.min()>=0
    i,j=np.nonzero(I==T[:,None]);w=(j>=10)&(j<=31);i=i[w];j=j[w]
    hi,u,lo=[P[i,j+h] for h in (-1,0,1)]
    strict=(hi>u)&(u>lo)
    alpha=np.divide(u-lo,hi-lo,out=np.zeros(len(i)),where=strict)
    def expand(v):
        ans=np.full(n,np.nan);ans[i]=v;return ans
    prev=A[i,j];post=A[i,j+2];target=A[i,j+1]
    out={'prev':expand(prev-target),'next':expand(post-target),'pair':expand((prev+post)/2-target),
         'base':expand(A[i,0]-target), 'interpolated':expand(np.where(strict,alpha*prev+(1-alpha)*post-target,np.nan))}
    for key,ix in [('prev',j),('next',j+2)]:
        out[key+'_min']=expand(C[i,ix,0]-C[i,j+1,1]);out[key+'_max']=expand(C[i,ix,1]-C[i,j+1,0])
    return out


def report():
    r=np.load(d/'native_support.npz')
    for k in 'BN':
        y,_,q,ids,size,_=data(k,True);tag='role_'+k.lower()+'tailword';z=np.load(d/(tag+'.npz'))
        assert z['code']==sha(p.with_name('role_btailword.py')) and z['caller']==sha(p.with_name(tag+'.py'))
        assert z['ref']==sha(d/'native_support.npz') and z['ck']==r['ck']
        assert int(z['dev'])==int(k=='N')
        A,C,P,I=[z[u] for u in ('ap','bounds','prob','idx')]
        assert I.max()<size and np.array_equal(I[:,:2],q)
        err=np.abs(A[:,0]-r[k][:,0]);print(k,z['gpu'],'drift mean max',err.mean(),err.max())
        x=compare(A,C,P,I,ids[y]);peak=np.isfinite(np.array(list(replay(k)))[:,0]).any(0)
        if k=='N':
            v=z['conditional'];np.testing.assert_array_equal(v[:,0,0],A[:,0])
            part=compare(v[:,:,0],v[:,:,1:],P,I,ids[y])
            for name in ('prev','next','pair','base','interpolated'):
                x['difference_'+name]=x[name]-part[name]
            x.update({'conditional_'+name:val for name,val in part.items()})
        else:assert not z['conditional'].size
        print('ties in probs',np.isfinite(x['pair']).sum()-np.isfinite(x['interpolated']).sum())
        for key,value in x.items():
            summary(y,key,value);summary(y,key+' matched',np.where(peak,value,np.nan))

if __name__=='__main__':report()
