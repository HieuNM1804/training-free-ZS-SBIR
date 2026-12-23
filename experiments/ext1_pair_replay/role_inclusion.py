"""Single-image inclusion probabilities for two different photo descriptions."""
from .radial import io,torch,np,metric
from . import native_ties as nt,refine_measure as rm

def encode(x,t,m,k):
    if k=='z':return rm.embed(x,t,m,False),0.
    out=x.new_empty(len(x),len(m));gap=0.
    def entropy(v):return -(v*v.log()).sum(1,keepdim=True)
    for i in range(0,len(x),256):
        sl=slice(i,i+256);a=rm.embed(x[sl],t,m,True).double()
        a=a/a.sum(1,keepdim=True)
        first=a.argmax(1,keepdim=True);rest=a.scatter(1,first,0.)
        den=(1-a).scatter(1,first,rest.sum(1,keepdim=True))
        b=rest/den
        other=(b.sum(1,keepdim=True)-b)*a+rest*(a.gather(1,first)/den.gather(1,first))
        h=(a+other)/2
        assert (h.sum(1)-1).abs().max()<1e-9 and h.max()<=.50000001 and h.min()>0
        assert (first==h.argmax(1,keepdim=True)).all()
        if k=='entropy':
            target=entropy(h);L=a.log();lo=torch.zeros_like(target);hi=lo+1
            for _ in range(24):
                mid=(lo+hi)*.5;over=entropy((L*mid).softmax(1))>target
                lo=torch.where(over,mid,lo);hi=torch.where(over,hi,mid)
            h=(L*mid).softmax(1);gap=max(gap,float((entropy(h)-target).abs().max()));assert gap<1e-5
        out[sl]=h*(m.min()/m).sqrt()
    return out,gap

@torch.inference_mode()
def run():
    io.setup();torch.set_num_threads(3);r,c=nt.cached();T,mu=rm.bank(c)
    x,g=c['q'].cuda(),c['g'].cuda()
    labels=torch.from_numpy(r['g']).long();y=labels[r['s']]
    assert (len(x),len(g))==(14179,17100)
    tags=['z','photo','reverse','entropy'];sums=[];errors=[];res=[]
    for key in tags:
        Q,_=encode(x,T[0],mu,key if key=='reverse' else 'z')
        G,e=encode(g,T[1],mu,key if key!='reverse' else 'z');res.append(e)
        out=[];err=0.
        for l in range(0,len(x),64):
            sl=slice(l,l+64);v=Q[sl]@G.T
            v=v.cpu();assert torch.isfinite(v).all()
            vals=[]
            for k,pk in ((0,100),(200,200)):
                a=metric.evaluate.batched_metrics(v,y[sl],labels,k,pk)
                ref=metric.metrics.evaluate_batch([(v[-1],y[sl][-1])],labels,k,pk)
                err=max(err,float((a[-1]-ref[0]).abs().max()));assert err<1e-6
                vals.append(a)
            out.append(torch.cat(vals,1))
        u=torch.cat(out).double()
        sums.append(torch.stack([u[y==j].sum(0) for j in range(25)]).numpy())
        print(key,u.mean(0).tolist(),err,flush=True);errors.append(err)
        del Q,G
    np.savez_compressed(io.OUT/'role_inclusion.npz',res=res,tags=tags,sums=sums,n=y.bincount().numpy(),err=errors,
        code=io.sha(__file__),rm=io.sha(rm.__file__),ev=io.sha(metric.evaluate.__file__),
        ref=io.sha(io.OUT/'native_support.npz'),gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
