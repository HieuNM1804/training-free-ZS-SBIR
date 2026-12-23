from .role_readspread_report import p,d,sha,np,W

def main():
    r=np.load(d/'native_support.npz');g=r['g'];s=r['s'];u=np.load(d/'role_bmated.npz')['V20'][:,0]
    assert np.array_equal(u,np.load(d/'role_nmated.npz')['V20'][:,0])
    def ci(key,x):
        v=100*(W@x);lo,hi=np.quantile(v[1:],[.025,.975],axis=0)
        print(key,' '.join('%+.5f [%.5f, %.5f] %d/25'%row for row in zip(v[0],lo,hi,(x>0).sum(0))))
    for i,k in enumerate('bn'):
        name='role_'+k+'bound';f=d/(name+'.npz');v=np.load(f);x=v['ap'].astype(float)
        assert v['code']==sha(p.with_name(name+'.py')) and v['ev']==r['ev'] and v['ref']==sha(d/'native_support.npz')
        assert np.max(abs(x[:,0,0]-r['BN'[i]][:,0]))<1e-5
        a=[];ys=[];count=0
        for j in np.unique(s):
            ix=np.where(s==j)[0];h,t=np.where(u[ix,None]>u[ix][None,:])
            if not len(h):continue
            pair=x[ix[np.array([h,t])]];A,C,U=pair.transpose(2,0,1,3)
            a.append(np.stack([A,C,U,(U-A).clip(min=0)]).mean(2));ys.append(g[j]);count+=len(h)
        print(name,sha(f),len(a),count);assert (len(a),count)==(2499,35852)
        a=np.array(a);ys=np.array(ys)
        A,C,U,L=np.array([a[ys==j].mean(0) for j in range(25)]).transpose(1,2,0,3)
        for key,z in [('A',A),('U',U),('A-U',A-U),('C-U',C-U),('A-C',A-C),('common excess',2*C-U-A),('harm',L)]:
            for m,val in [('easy',z[0]),('hard',z[1]),('gap',z[0]-z[1])]:ci(key+' '+m,val)
if __name__=='__main__':main()
