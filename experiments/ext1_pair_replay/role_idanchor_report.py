"""Audit reference choice in the two-way interaction and its extrema."""
from .role_b1spectrum_report import read,decompose,d,np,W

def main():
    f=np.load(d/'role_b1spectrum.npz');y=f['g'][f['src']];den=W@np.bincount(y)
    def show(name,x):
        z=np.bincount(y,weights=x);o=100*(W@z)/den
        print(name,np.round(np.r_[o[0],np.quantile(o[1:],[.025,.975])],5),sum(z>0))
    t=np.concatenate([read('role_b1spectrum'+s,k)[1] for k,s in enumerate(['','_w'])],1).astype(float).reshape(2,2,2,2,-1)
    b=t[0,0,0,0];w=t[1,1,1,1];net=decompose(t)[1][0,1]
    for name,c in [('B',b),('W',w),('mid',(b+w)/2),('mean',t.mean((0,1,2,3)))]:
        gain=decompose(np.maximum(t-c,0))[1][0,1];avoid=-decompose(np.maximum(c-t,0))[1][0,1]
        np.testing.assert_allclose(gain+avoid,net,rtol=0,atol=1e-10)
        print(name);show('gain',gain);show('avoid',avoid);show('avoid-gain',avoid-gain)
    low=[];high=[]
    for i,j in np.ndindex(2,2):
        a=t[:,i,j,:];on=[a[0,0],a[1,1]];off=[a[0,1],a[1,0]]
        high.append(np.maximum(*on)-np.maximum(*off));low.append(np.minimum(*on)-np.minimum(*off))
    hi=np.mean(high,0);lo=np.mean(low,0);np.testing.assert_allclose(hi+lo,net,atol=1e-10)
    show('best',hi);show('worst',lo);show('worst-best',lo-hi);show('net',net)
if __name__=='__main__':main()
