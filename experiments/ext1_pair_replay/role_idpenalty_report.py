"""Separate counts and rank denominators for each positive photo on Ext-1."""
from .role_b1spectrum_report import read,decompose,d,p,np,W,sha

def main():
    f=np.load(d/'role_b1spectrum.npz');y=f['g'][f['src']];den=W@np.bincount(y)
    def show(name,x):
        z=np.bincount(y,weights=x);o=100*(W@z)/den
        print(name,np.round(np.r_[o[0],np.quantile(o[1:],[.025,.975])],6),sum(z>0))
    t=np.concatenate([read('role_b1spectrum'+s,k)[1] for k,s in enumerate(['','_w'])],1).astype(float).reshape(2,2,2,2,-1)
    net=decompose(t)[1][0,1];rows=[]
    for j,k in enumerate('bn'):
        file=d/('role_'+k+'idpenalty.npz');v=np.load(file);x=v['data'];assert x.shape==(2,14179,11)
        assert v['code']==sha(p.with_name('role_bidpenalty.py')) and v['dev']==str(j)
        assert v['ck']==f['ck'] and v['cache']==f['cache'] and v['ev']==f['evaluator'] and v['body']==f['inv']
        m=t[:,:,j].transpose(1,3,0,2).reshape(2,14179,4);err=abs(m-x[:,:,:4]).max()
        print(k,sha(file),v['gpu'],err);assert err<1.e-6 and np.isfinite(x).all()
        np.testing.assert_allclose(x[:,:,:4],np.load(d/f'role_{k}idxor.npz')['data'][:,:,:4],atol=1e-10,rtol=0)
        for i in [4,6,8]:np.testing.assert_allclose(x[:,:,i]+x[:,:,i+1],x[:,:,0]-x[:,:,1]-x[:,:,2]+x[:,:,3],rtol=0,atol=1e-10)
        rows.extend(x)
    m=np.stack(rows).mean(0);raw=m[:,0]-m[:,1]-m[:,2]+m[:,3];np.testing.assert_allclose(raw,net,atol=1.e-6,rtol=0)
    show('interaction',raw);show('AUC',m[:,10])
    for i,key in zip([4,6,8],['mean','geometric','inverse mean rank']):
        a,b=m[:,i],m[:,i+1];print(key);show('counts',a);show('penalty',b);show('difference',a-b)
if __name__=='__main__':main()
