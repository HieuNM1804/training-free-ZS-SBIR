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
        print(h,'support',both.sum())
        F,H,R=np.load(d/f'role_{k}axis.npz')['data'][:,[0,4,8]].T.astype(float)
        def center(v):return (v-(np.bincount(y,both*v)/np.bincount(y,both))[y])*both
        D=center(x-z);den=np.bincount(y,D*D)
        for name,v in [('H',H),('R',R),('F',F),('F-H',F-H),('F-R',F-R),('F-max',F-np.maximum(H,R))]:
            summary(name+' sketch higher',v,both&(x>z+1e-9));summary(name+' photo higher',v,both&(z>x+1e-9))
            num=np.bincount(y,center(v)*D);s=boot@den;lo,hi=np.quantile((boot[s>0]@num)/s[s>0],[.025,.975]);print(name,'slope','%.5f [%.5f, %.5f]'%(num.sum()/den.sum(),lo,hi))
if __name__=='__main__':report()
