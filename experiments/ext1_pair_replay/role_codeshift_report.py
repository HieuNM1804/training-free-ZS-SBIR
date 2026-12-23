"""Post-scoring conditional label diagnostics, held out by photograph ID."""
from .role_leader_report import d,p,sha,np,r,y

def report():
    src=r['s'];g=r['g'];ids=np.unique(src);ng=len(g);ns=np.bincount(src,minlength=ng)
    assert len(ids)==2500 and (np.bincount(g[ids])==100).all()
    fold=np.full(ng,-1);rng=np.random.default_rng(42)
    for j in range(25):fold[rng.permutation(ids[g[ids]==j])]=np.arange(100)%2
    boot=np.random.default_rng(42).multinomial(25,[.04]*25,size=5000)
    def draw():
        order=rng.permutation(len(y));return order[np.unique(src[order],return_index=True)[1]]
    single=[draw() for _ in range(32)]
    def summary(label,v,w):
        num=np.bincount(y,v*w,minlength=25);den=np.bincount(y,w,minlength=25);ok=boot@den>0
        lo,hi=np.percentile(100*(boot[ok]@num)/(boot[ok]@den),[2.5,97.5]);print(label,round(100*num.sum()/den.sum(),4),round(lo,4),round(hi,4),'n',int(den.sum()))
    for k,h,n in [('b','B',601),('n','N',32875)]:
        a=np.load(d/f'role_{k}signmap.npz');b=np.load(d/f'role_{k}leader.npz');q=a['idx'][:,0];photo=b[h+'id'][:,0]
        assert np.array_equal(a['met'][0],b[h+'S'][0]) and np.array_equal(r[h][:,:2],a['met'][0]);assert (q<n).all() and (photo<n).all()
        gain=a['met'][0,:,0].astype(float)-np.load(d/f'role_{k}axis.npz')['data'][:,4]
        def purity(words,source):
            code=fold[source]*n+words;other=(1-fold[src])*n+q;w=1/np.bincount(source,minlength=ng)[source]
            den=np.bincount(code,w,minlength=2*n)[other];num=np.bincount(25*code+g[source],w,minlength=50*n)[25*other+y]
            return den,np.divide(num,den,out=np.zeros_like(num),where=den>0)
        count,x=purity(q,src);mass,z=purity(photo[ids],ids);both=(count>0)&(mass>0)
        print(h,'support',int(sum(count>0)),int(sum(mass>0)),int(sum(both)))
        for l,v in [('sketch',x),('photo',z),('difference',x-z)]:summary(l,v,both)
        equal=np.zeros(len(src));weight=np.zeros(len(src))
        for j in single:
            a,b=purity(q[j],src[j]);ok=(a>0)&(mass>0);equal+=ok*(b-z);weight+=ok
        summary('single paired difference',np.divide(equal,weight,out=np.zeros_like(equal),where=weight>0),weight/len(single))
        for l,keep in [('sketch purer',x>z+1e-9),('photo purer',z>x+1e-9),('equal',abs(x-z)<=1e-9)]:
            if (both&keep).any():summary('full-head '+l,gain,both&keep)
        A=(x-z)*both;B=gain*both
        def remove_mean(v):
            den=np.bincount(y,both);return v-both*(np.bincount(y,v)/den)[y]
        A=remove_mean(A);B=remove_mean(B);summary('within class cov x100',A*B,both)
        print('within class correlation',round(float(A@B/np.linalg.norm(A)/np.linalg.norm(B)),5))
if __name__=='__main__':report()
