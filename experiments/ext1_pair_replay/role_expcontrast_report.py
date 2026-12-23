from .role_readspread_report import p,d,sha,np,W

def main():
    r=np.load(d/'native_support.npz');src=r['s'];y=r['g'][src]
    for i,l in enumerate('bn'):
        name='role_'+l+'expcomp';f=d/(name+'.npz');v=np.load(f);g=d/('role_'+l+'noun.npz');key=np.load(g)['idx']
        assert v['ref']==sha(g) and v['base']==sha(d/'native_support.npz') and v['code']==sha(p.with_name(name+'.py'))
        assert v['dev']==str(i) and v['err']<1e-10 and v['checked']==180
        def count(a):
            _,idx,num=np.unique(a,return_inverse=True,return_counts=True);return np.bincount(idx,weights=multi)[idx]
        multi=np.bincount(src)[src]>1
        c=count(key);m=count(40000*y+key);u=count(40000*src+key)
        ok=(m>u)&(c>m);A=v['score'][ok];loss=1-r['BN'[i]][:,0]
        assert np.array_equal(v['cnt'][ok],np.c_[m-u,c-m][ok]) and np.array_equal(ok,v['cnt'].prod(1)>0)
        old=np.load(d/('role_'+l+'fresh.npz'));assert np.array_equal(v['cnt'],old['cnt'])
        np.testing.assert_allclose(A[:,:,[0,4]],old['score'][ok][:,1:,[3,1]],atol=1e-12,rtol=0)
        assert A.min()>=0 and A.max()<=1
        n=np.bincount(y[ok],minlength=25);print(name,sha(f),len(A),len(A)/len(y),loss[ok].sum()/loss.sum(),(n>0).sum(),int(v['cnt'].prod(1).sum()))
        def ci(label,x):
            z=np.stack([np.bincount(y[ok],q,minlength=25) for q in x.T],1)
            b=100*(W@z)/(W@n)[:,None];lo,hi=np.quantile(b[1:],[.025,.975],axis=0)
            print(label,' '.join('%+.4f [%.4f, %.4f] %d/25'%row for row in zip(b[0],lo,hi,(z>0).sum(0))))
        V,L,Q,G,E,T=A.transpose(2,0,1)
        for label,x in [('cls',V),('linear',L),('qexp',Q),('gexp',G),('exp',E),('dot',T),('text-cls',L-V),('exp-text',E-L),('norm',T-E),('sketch share',(Q-L+E-G)/2),('candidate share',(G-L+E-Q)/2),('interaction',E-Q-G+L)]:
            ci(label,np.c_[x,x[:,1]-x[:,0]])
if __name__=='__main__':main()
