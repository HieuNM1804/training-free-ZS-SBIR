"""Small independent checks using synthetic inputs only."""
from .role_btailword import t,np,ap,omit,assessed,radius

def check():
    t.manual_seed(42);t.set_num_threads(1)
    for k in [601,32875]:
        lx=t.randn(7,k,dtype=t.double);lx[0,0]=85;lx[1,1:4]=4
        P=lx.softmax(1);G=t.randn(27,k,dtype=t.double);G[-1]=G[-2]
        if k>601:G=G.softmax(1)
        I=lx.argsort(dim=1,descending=True,stable=True)[:,:33]
        g=t.arange(len(G))%3;y=t.arange(len(P))%3;err=0;changed=0;gap=0;rad=radius(P,G.abs().amax())
        for j,s in enumerate(omit(P,G,I)):
            H=P.clone()
            if j:H[t.arange(len(P)),I[:,j-1]]=0
            direct=H@G.T;err=max(err,float((s-direct).abs().max()))
            assert t.allclose(s,direct,atol=1e-12,rtol=1e-10)
            a,lo,hi=assessed(s,g,y,rad).T
            b=ap(direct,g,y)
            assert ((s-direct).abs()<=rad).all()
            assert (lo<=b).all() and (b<=hi).all() and (lo<=a).all() and (a<=hi).all()
            r1=s.argsort(dim=1,descending=True,stable=True);r2=direct.argsort(dim=1,descending=True,stable=True)
            assert t.equal(G[r1[r1!=r2]],G[r2[r1!=r2]])
            changed+=int((r1!=r2).any(1).sum());gap=max(gap,float((b-a).abs().max()))
            h=g.numpy()[np.argsort(-s.numpy(),axis=1,kind='stable')]==y.numpy()[:,None]
            gold=(h.cumsum(1)*h/np.arange(1,len(g)+1)).sum(1)/h.sum(1)
            np.testing.assert_allclose(a.numpy(),gold,atol=1e-14,rtol=0)
        assert j==33;print(k,'238 AP checks passed, max score error',err,'duplicate order changes',changed,'max AP gap',gap)
def check_mass():
    from .role_btailword import complement,peakless,paired
    P=t.tensor([[.5,.3,.15,.05]],dtype=t.double)
    G=t.tensor([[1e-24,3e-24,1.,1e-24],[2e-24,1e-24,1.,2e-24]],dtype=t.double)
    pk,rest,_=complement(G)
    t.testing.assert_close(peakless(P,G,pk)/rest,t.tensor([[.29,.28]],dtype=t.double),atol=1e-15,rtol=0.)
    for size in [601,32875]:
        P=t.randn(4,size,dtype=t.double).softmax(1)
        I=P.argsort(dim=1,descending=True,stable=True)[:,:33]
        G=t.randn(17,size,dtype=t.double);G[:4].scatter_(1,I[:,10:11],65.)
        G=G.softmax(1);G[-1]=G[-2];cache=complement(G)
        g=t.arange(len(G))%3;y=t.arange(len(P))%3
        a,v=paired(P,G,I,g,y,radius(P,G),cache)
        assert t.equal(a[:,0],v[:,0]) and t.isfinite(v).all()
        for j in range(33):
            direct=[]
            for i,x in enumerate(I[:,j]):
                H=G.clone();H[:,x]=0
                direct.append((H/H.sum(1,keepdim=True))@P[i])
            gold=ap(t.stack(direct),g,y);mid,lo,hi=v[:,j+1].T
            assert (lo<=gold).all() and (gold<=hi).all() and (lo<=mid).all() and (mid<=hi).all()
        print(size,'132 normalized AP checks and cancellation example passed')
if __name__=='__main__':check();check_mass()
