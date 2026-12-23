"""Exact pair contributions to diagonal rank reversals in the 601-name experiment."""
from .role_b1spectrum_report import read,decompose,d,p,np,W,sha

def main():
    f=np.load(d/'role_b1spectrum.npz');y=f['g'][f['src']];den=W@np.bincount(y)
    def show(name,x):
        z=np.bincount(y,weights=x);o=100*(W@z)/den
        print(name,np.round(np.r_[o[0],np.quantile(o[1:],[.025,.975])],6),sum(z>0))
    t=np.concatenate([read('role_b1spectrum'+s,k)[1] for k,s in enumerate(['','_w'])],1).astype(float).reshape(2,2,2,2,-1)
    net=decompose(t)[1][0,1];rows=[]
    for j,k in enumerate('bn'):
        file=d/('role_'+k+'idxor.npz');v=np.load(file);x=v['data'];assert x.shape==(2,14179,12)
        assert v['code']==sha(p.with_name('role_bidxor.py')) and v['dev']==str(j)
        assert v['ck']==f['ck'] and v['cache']==f['cache'] and v['ev']==f['evaluator'] and v['body']==f['inv']
        m=t[:,:,j].transpose(1,3,0,2).reshape(2,14179,4);err=abs(m-x[:,:,:4]).max()
        print(k,sha(file),v['gpu'],err);assert err<1.e-6
        assert np.min(x)>=0 and np.isfinite(x).all();rows.extend(x)
    values=np.stack(rows);m=values.mean(0);a,b,c,e=m[:,4:8].T
    raw=m[:,0]-m[:,1]-m[:,2]+m[:,3];np.testing.assert_allclose(raw,net,atol=1.e-6,rtol=0)
    n=np.bincount(f['g'])[y];total=int(np.sum(n*(17100-n)))*4
    print('pair comparisons',total,'counts',values[:,:,8:].sum((0,1)).astype(np.int64))
    for k,x in [('interaction',raw),('strict benefit',a),('strict damage',b),('strict net',a-b),('tied benefit',c),('tied damage',e),('other',raw-(a-b+c-e)),('strict minus rest',2*(a-b)-raw)]:show(k,x)
    print('strict net fraction',round((a-b).sum()/raw.sum(),7))
if __name__=='__main__':main()
