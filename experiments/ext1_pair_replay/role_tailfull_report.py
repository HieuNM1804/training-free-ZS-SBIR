"""Compare the full-dictionary path across name ranks without deleting any word."""
from .role_tailmass_report import np,d,summary,rows,data
from .role_b1spectrum_report import read,decompose
from .role_b1shape_report import read as shape

def report():
    y,ok,deep,b,_=rows('W');deep &= b
    _,_,q,ids,_,_=data('B',True);t=ids[y];r=np.load(d/'native_support.npz')
    top=ok&(t==q[:,0])&(t==r['Wqt']);s=r['s'];g=r['g']
    assert deep.sum()==851 and top.sum()==4635 and not (deep&top).any()
    ref=np.load(d/'role_b1channel.npz');F=np.concatenate([shape(i,ref)[1] for i in (0,1)])
    A=np.concatenate([read('role_b1spectrum'+('_w' if i else ''),i)[1] for i in (0,1)],1).astype(float)
    np.testing.assert_array_equal(A[0,[0,3]],F[[0,7],:,0]);np.testing.assert_array_equal(A[3,3],r['W'][:,0])
    V,H=decompose(A.reshape(2,2,2,2,-1))
    length=F[7,:,0]-F[5,:,0];shift=F[7,:,0]-F[6,:,0];empty=(F[7,:,2]==0).astype(float)-(F[5,:,2]==0)
    for tag,f in [('deep',deep),('top',top),('missing',~ok),('all',y>=0)]:
        for name,x in zip(['length','shift','empty','q-order','q-values','g-order','g-values','joint','total'],[length,shift,empty,*V,H[0,1],A[3,3]-A[0,0]]):
            summary(y,tag+' '+name,np.where(f,x,np.nan))
    def avg(a,u):
        count=np.bincount(u,minlength=len(g));sums=np.bincount(u,weights=a,minlength=len(g))
        return np.where(count>0,sums/count.clip(min=1),np.nan)
    def cls(a):
        v=np.isfinite(a);return avg(a[v],g[v])[:25]
    for name,x in [('length',length),('empty',empty),('total',A[3,3]-A[0,0])]:
        u,v=[avg(x[f],s[f]) for f in (deep,top)]
        print(name,'paired sources',np.isfinite(u-v).sum())
        for tag,z in [('separate',cls(u)-cls(v)),('paired',cls(u-v))]:summary(np.arange(25),tag,z)
if __name__=='__main__':report()
