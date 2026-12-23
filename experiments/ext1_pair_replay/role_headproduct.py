"""Remove only cross-head covariance of messages under the frozen radial measure."""
from .radial import io, torch as t, np, freeze, radial, normalize, signed_root, metric
from . import role_secant as se

def stream(role,ij,scale,mode,errors):
    V,O,op,meta=freeze.cached(role);op={k:v.double() for k,v in op.items()}
    W=freeze.linear(t.eye(768,dtype=t.double,device='cuda'),op)
    head=t.arange(768,device='cuda')//64
    mask=(head[:,None]==head[None]).double()
    if mode=='random':mask=t.eye(768,dtype=t.double,device='cuda')*(704/767)+(63/767)
    for i in range(0,len(V),32):
        sl=slice(i,i+32);x=(V[sl].cuda().double()*O['attention'][sl].cuda().double()[...,None]).transpose(1,2).flatten(2)
        m=x@W;ell=m.norm(dim=2,keepdim=True);h=ell.sqrt();a=x/h;h=h/t.sqrt(ell.sum(1,keepdim=True))
        mu=h.mT@a;D=a-h@mu;u=mu@W;C=D.mT@D
        if i==0:
            err=((u.mT@u+W.mT@(C@W))-radial(freeze.linear(x,op))).abs().max()
            assert err.item()<1e-9 and (h.mT@D).abs().max()<1e-9
            errors.append(float(err))
        z=u.mT@u+W.mT@((C*mask)@W)
        yield i,normalize(signed_root(z[:,ij[0],ij[1]])*scale).float(),meta['sha256']

@t.inference_mode()
def run():
    io.setup(); t.set_num_threads(3); rows=[];extra=[];errors=[]
    ij=t.triu_indices(512,512,device='cuda');scale=(1+(ij[0]!=ij[1]).double()).sqrt()
    bank=t.empty(17100,len(scale),device='cuda')
    _,lab,s=io.labels(); y=lab[s].long();n=s.bincount()[s].double()
    for tag in ('head','random'):
        for i,v,ph in stream('photo',ij,scale,tag,errors):bank[i:i+len(v)]=v
        assert i+len(v)==17100;print(tag,'gallery',flush=True);out=[]
        for i,v,sk in stream('sketch',ij,scale,tag,errors):out.append((v@bank.T).cpu())
        score=t.cat(out);del out;assert len(score)==14179
        assert score.abs().max()<=1
        rows.append(se.assess(score,tag)); vals=[]
        for l in range(0,len(y),64):
            sl=slice(l,l+64);q=score[sl]
            m=metric.evaluate.batched_metrics(q,y[sl],lab,200,200)
            ref1=metric.metrics.evaluate_batch([(q[-1],y[sl][-1])],lab,200,200)
            assert (m[-1]-ref1[0]).abs().max()<1e-6
            vals.append(m.double())
        extra.append(t.zeros(25,2,dtype=t.double).index_add_(0,y,t.cat(vals)).numpy())
    np.savez_compressed(io.OUT/'role_headproduct.npz',a=rows,extra=extra,errors=errors,sk=sk,ph=ph,code=io.sha(__file__),sec=io.sha(se.__file__),ev=io.sha(metric.evaluate.__file__),gpu=t.cuda.get_device_name())
if __name__=='__main__':run()
