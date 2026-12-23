"""Read out each image at a fixed order-two divergence from the text prior."""
from .radial import io,torch,np,metric
from . import native_ties as nt,refine_measure as rm,information_state as state

def project(logits,mass):
    # Reference event: perfectly identify one of the 601 equiprobable public names.
    target=601.
    L=logits.double()
    L=L-L.amax(dim=1,keepdim=True)
    mu=mass.double()/mass.double().sum()
    assert ((L.eq(0)*mu).sum(1)<1/target).all(), 'The requested information is unattainable for this tie.'
    logmu=mu.log()
    def posterior(t):
        p=(L*t+logmu).softmax(1)
        B=(p.square()/mu).sum(1,keepdim=True)
        return p,B
    lo=L.new_zeros(len(L),1);hi=lo+1
    for _ in range(64):
        under=posterior(hi)[1]<target
        if not under.any():break
        lo=torch.where(under,hi,lo)
        hi=torch.where(under,hi*2,hi)
    else:raise ArithmeticError('No bracket')
    for _ in range(34):
        t=(lo+hi)*.5
        under=posterior(t)[1]<target
        lo=torch.where(under,t,lo)
        hi=torch.where(under,hi,t)
    t=(lo+hi)*.5;p,B=posterior(t)
    f=(p/(target*mu).sqrt()).float()
    return f,t[:,0],(B[:,0]/target-1).abs()

def embed(X,T,mu):
    out=torch.empty(len(X),len(mu),device=X.device)
    stats=[];err=0.
    for l in range(0,len(X),384):
        sl=slice(l,l+384)
        L=100*(X[sl]@T.T)
        z,t,r=project(L,mu)
        out[sl]=z
        if l==0:
            single=project(L[:1],mu)[0]
            scaled=project(3*L[:8].double()-11,mu)[0]
            err=max(float((single-z[:1]).abs().max()),float((scaled-z[:8]).abs().max()))
            assert err<1e-6
            one=project(100*(X[:1]@T.T),mu)[0]
            torch.testing.assert_close(one,single,atol=5.e-5,rtol=5.e-4)
        stats.append(torch.stack((t,r,(z.norm(dim=1)-1).abs().double()),1).cpu())
        if l%4608==0:print('images',l,flush=True)
    a=torch.cat(stats).numpy()
    assert np.isfinite(a).all() and a[:,1].max()<1.e-7 and a[:,2].max()<1.e-5
    return out,a,err

@torch.inference_mode()
def run():
    io.setup();torch.set_num_threads(3);r,c=nt.cached();T,mu=rm.bank(c)
    Q,q,e=embed(c['q'].cuda(),T[0],mu)
    G,g,b=embed(c['g'].cuda(),T[1],mu)
    x=state.evaluate(Q,G,r)
    print('mAP P@100 low high source win tie',x.mean(0),e,b,flush=True)
    np.savez_compressed(io.OUT/'equal_info.npz',q=q,g=g,err=[e,b],x=x,code=io.sha(__file__),
        ref=io.sha(io.OUT/'native_support.npz'),nt=io.sha(nt.__file__),rm=io.sha(rm.__file__),
        base=io.sha(state.__file__),ev=io.sha(metric.evaluate.__file__),gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
