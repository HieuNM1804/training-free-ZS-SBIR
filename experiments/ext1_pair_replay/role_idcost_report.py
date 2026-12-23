"""Positive and negative AP changes, both measured against fixed B1."""
from .role_b1spectrum_report import read,decompose,d,np,W

def main():
    f=np.load(d/'role_b1spectrum.npz');y=f['g'][f['src']];den=W@np.bincount(y)
    def stat(x):
        z=np.bincount(y,weights=x);o=100*(W@z)/den
        return np.round(np.r_[o[0],np.quantile(o[1:],[.025,.975])],5),sum(z>0)
    table=np.concatenate([read('role_b1spectrum'+s,k)[1] for k,s in enumerate(['','_w'])],1).astype(float).reshape(16,-1)
    delta=(table-table[0]).reshape(2,2,2,2,-1)
    gain,cg=decompose(np.maximum(delta,0));loss,cl=decompose(np.maximum(-delta,0));net,cn=decompose(delta)
    np.testing.assert_allclose(gain-loss,net,atol=1e-10);np.testing.assert_allclose(cg-cl,cn,atol=1e-10)
    best=[table[15]]
    for i,n in enumerate(['q order','q levels','g order','g levels']):
        best.append(table[15-(8>>i)]);off=best[-1]-table[15];print(n)
        for key,x in [('gain',gain[i]),('loss',loss[i]),('net',net[i]),('g levels loss minus this',loss[3]-loss[i]),('reverse',off),('oracle',np.maximum(off,0))]:
            print(key,*stat(x))
    for key,x in [('all gain',gain.sum(0)),('all loss',loss.sum(0)),('interaction gain',cg[0,1]),('interaction loss',cl[0,1]),('any one oracle',np.max(best,axis=0)-table[15])]:print(key,*stat(x))
if __name__=='__main__':main()
