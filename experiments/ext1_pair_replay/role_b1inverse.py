"""Frozen 601-concept query decoder, same source posterior and raw gallery as B1."""
from pathlib import Path
from .radial import torch as t,np,io,metric,normalize
from . import native_ties as nt,paired_rivals as pv,role_unitspan as us,role_energyclamp as ec


def source(model,images):
    rows = []
    for batch in images.split(128):
        q = normalize(batch.double(),dim=-1)
        q = normalize(q-(q@model.domain)@model.domain.T,dim=-1)
        q = normalize(q-(q@model.common)@model.common.T,dim=-1)
        q = normalize((q@model.input_basis)*model.input_scale,dim=-1)
        rows.append(30*(q@model.atoms.T))
    return t.cat(rows)


def inverse(F,logit):
    # Shift invariance removes the log partition exactly.
    A = F-F.mean(0)
    U,s,Vt = t.linalg.svd(A,full_matrices=False)
    assert s.min()>s.max()*max(F.shape)*t.finfo(F.dtype).eps
    target = (logit-logit.mean(1,keepdim=True))/100
    rhs = (target@U)*s
    alpha = rhs/s.square()
    y,l = us.ball(alpha,s.square())
    unbound = alpha@Vt
    solution = y@Vt
    residual = solution@A.T-target
    gap = residual.square().sum(1)-(target.square().sum(1)-(y*rhs).sum(1)-l[:,0])
    cert = t.stack([(residual@A+l*solution).abs().max(),gap.abs().max(),
                    (solution.norm(dim=1)-1).clamp_min(0).max(),
                    (l[:,0]*(solution.square().sum(1)-1)).abs().amax()])
    return solution,unbound,s,l[:,0],cert


def audit(a,b,p):
    d = b-a
    err = (d-d.mean(1,keepdim=True)).square().mean(1).sqrt()
    top = (a.argmax(1)==b.argmax(1)).double()
    loss = (p*(a.log_softmax(1)-b.log_softmax(1))).sum(1)
    numerator,denom = [],[]
    i,j = t.triu_indices(a.shape[1],a.shape[1],1,device=a.device)
    for k in range(0,len(a),64):
        sl = slice(k,k+64)
        v,w,prob = a[sl],b[sl],p[sl]
        weight = prob[:,i]*prob[:,j]
        win = ((v[:,i]-v[:,j])*(w[:,i]-w[:,j])).sign()
        numerator.append((weight*(win+1)/2).sum(1))
        denom.append(weight.sum(1))
    agree = t.cat(numerator)/t.cat(denom)
    return t.stack([err,top,loss,agree],1)


@t.inference_mode()
def run(path=__file__,extra=False):
    io.setup()
    t.set_num_threads(2)
    ref,c = nt.cached()
    assert c['W'].shape==(2,601,512)
    model = pv.rebuild(*c['W'])
    q,g = c['q'].cuda(),c['g'].cuda()
    F = c['W'][1].cuda().double()
    x = source(model,q)
    p = x.softmax(1)
    base = pv.query(model,q,601,30.)
    repro = normalize(p@model.output_atoms,dim=1).float()
    err = (base-repro).abs().amax()
    assert err<1.e-6
    y,free,s,l,check = inverse(F,x)
    print('inverse',float(err),check.tolist(),int((l>0).sum()),s[[0,-1]].tolist(),flush=True)
    assert check.max()<1.e-8
    if extra:
        conditions = [('unit_free',normalize(free,dim=1).float()),('direct',normalize(p@F,dim=1).float())]
    else:
        conditions = [('B1',base),('unit',normalize(y,dim=1).float())]
    rows,ev,audits = [],[],[]
    for key,vec in conditions:
        assert (vec.norm(dim=1)-1).abs().max()<1.e-5
        diagnostic = t.stack([audit(x,100*(vec.double()@table.T),p) for table in (F,model.target)])
        assert diagnostic.isfinite().all()
        audits.append(diagnostic.cpu())
        print(key,'F, T',diagnostic.mean(1).tolist(),flush=True)
        batch = ((j,(vec[j:j+64]@g.T).cpu()) for j in range(0,len(q),64))
        out,e = ec.assess(batch)
        rows.append(out)
        ev.append(e)
        print(key,'scores',out.astype(float).mean(0),flush=True)
    _,lab,src = io.labels()
    labels = lab[src]
    sums = np.stack([np.stack([out[labels.numpy()==k].astype(float).sum(0) for k in range(25)]) for out in rows])
    a = t.stack(audits)
    diag = t.stack([a[:,:,labels==k].sum(2) for k in range(25)],2)
    np.savez_compressed(io.OUT/(Path(path).stem+'.npz'),sums=sums,ap=np.stack(rows)[:,:,0].astype('float32'),
                        stats=diag.numpy(),tags=[k for k,_ in conditions],err=ev,check=check.cpu().numpy(),
                        norm=free.norm(dim=1).float().cpu().numpy(),active=int((l>0).sum()),
                        repro=err.item(),spec=s.cpu().numpy(),g=lab.numpy(),src=src.numpy(),
                        code=io.sha(path),body=io.sha(__file__),us=io.sha(us.__file__),pv=io.sha(pv.__file__),
                        ec=io.sha(ec.__file__),nt=io.sha(nt.__file__),cache=ref['cache'],ck=io.visual.CHECKPOINT_SHA,
                        ref=io.sha(io.OUT/'native_support.npz'),evaluator=io.sha(metric.evaluate.__file__),
                        gpu=t.cuda.get_device_name())


if __name__=='__main__':
    run()
