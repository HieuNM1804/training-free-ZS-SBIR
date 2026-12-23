"""Closed-form constrained projection of a fixed CLIP logit vector. No training."""
from pathlib import Path
from .role_span import t,np,io,rm,nt,ec
from . import role_span as sp


def ball(alpha,s2):
    r = alpha*s2
    active = alpha.norm(dim=1,keepdim=True)>1
    # r-norm is a certified upper bracket for the secular root.
    hi = t.where(active,r.norm(dim=1,keepdim=True),0.)
    lo = t.zeros_like(hi)
    for _ in range(72):
        mid = (lo+hi)/2
        high = (r/(s2+mid)).square().sum(1,keepdim=True)<=1
        hi = t.where(high,mid,hi)
        lo = t.where(high,lo,mid)
    y = t.where(active,r/(s2+hi),alpha)
    return y,hi


def project(images,x,y,w):
    w = w/w.sum()
    X,Y,_,N,H,R = sp.project(x,y,w)
    _,s,vt = t.linalg.svd(R,full_matrices=False)
    s2 = s.square()
    a = images@H.T
    alpha = a@vt.T
    v,l = ball(alpha,s2)
    prod = alpha*s2
    bounded = v@vt
    scaled = t.nn.functional.normalize(a,dim=1)
    cov = lambda m:m.T@(w[:,None]*m)
    norm = lambda z,M: ((z@M)*z).sum(1)
    total = norm(images,cov(X))
    free = norm(images,cov(N))
    cost = lambda q:free+((alpha-q).square()*s2).sum(1)
    primal = total-2*(v*prod).sum(1)+(v.square()*s2).sum(1)
    dual = total-(v*prod).sum(1)-l[:,0]
    qn = scaled@vt.T
    dy = norm(images,cov(X-Y))
    # Independently verify a direct text response on a fixed, small sample.
    m = min(64,len(images))
    direct = ((images[:m]@X.T-bounded[:m]@Y.T).square()*w).sum(1)
    errors = t.stack([(cost(v)-primal).abs().amax(),(primal-dual).abs().amax(),
                      ((s2+l)*v-prod).abs().amax(),(l[:,0]*(v.square().sum(1)-1)).abs().amax(),
                      (v.norm(dim=1)-1).clamp_min(0).amax(),(direct-primal[:m]).abs().amax(),
                      (total-(alpha*prod).sum(1)-free).abs().amax(),
                      (cost(v)-cost(qn)).clamp_min(0).amax()])
    assert errors.max()<1.e-10,errors
    stats = t.stack([total,dy,free,cost(v),cost(qn),a.norm(dim=1),bounded.norm(dim=1),l[:,0]],1)
    return bounded,scaled,stats,errors


@t.inference_mode()
def run(path=__file__,idx=0):
    io.setup()
    t.set_num_threads(2)
    ref,c = nt.cached()
    E,mu = rm.bank(c)
    v = c[['q','g'][idx]].cuda().double()
    x,y = E[idx],E[1-idx]
    constrained,naive,stats,errors = project(v,x.double(),y.double(),mu.double())
    print(idx,'ratio',stats.mean(0).tolist(),errors.tolist(),flush=True)
    fixed = rm.embed(c[['g','q'][idx]].cuda(),y,mu,False)
    _,lab,src = io.labels()
    target = lab[src].numpy()
    sums,ap,err = [],[],[]
    for tag,z in [('ball',constrained),('rescale',naive)]:
        test = rm.embed(z.float(),y,mu,False)
        Q,M = (test,fixed) if idx==0 else (fixed,test)
        batch = ((l,(Q[l:l+64]@M.T).cpu()) for l in range(0,len(Q),64))
        a,e = ec.assess(batch)
        sums.append(np.stack([a[target==j].astype(float).sum(0) for j in range(25)]))
        ap.append(a[:,0].astype('float32'))
        err.append(e)
        print(idx,tag,a.astype(float).mean(0),e,flush=True)
        del test,Q,M
    # Compare against the existing QR run by source hash. No image references in extraction.
    cols = stats.double().cpu()
    frac = cols[:,2:5]/cols[:,:1]
    misc = t.stack([cols[:,2]/cols[:,1],cols[:,3]/cols[:,1],cols[:,2]/cols[:,3]],1)
    ns = t.cat([frac,misc],1)
    classes = lab[src] if idx==0 else lab
    by_class = t.stack([ns[classes==j].mean(0) for j in range(25)])
    np.savez_compressed(io.OUT/(Path(path).stem+'.npz'),idx=idx,sums=sums,ap=ap,err=err,
                        ratios=by_class.numpy(),avg=ns.mean(0).numpy(),energy=cols.sum(0).numpy(),
                        norm=cols[:,5].float().numpy(),active=int((cols[:,7]>0).sum()),check=errors.cpu().numpy(),
                        src=src.numpy(),g=lab.numpy(),code=io.sha(path),body=io.sha(__file__),
                        sp=io.sha(sp.__file__),nt=io.sha(nt.__file__),ec=io.sha(ec.__file__),
                        rm=io.sha(rm.__file__),ck=io.visual.CHECKPOINT_SHA,cache=ref['cache'],
                        ref=io.sha(io.OUT/'native_support.npz'),gpu=t.cuda.get_device_name())


if __name__=='__main__':
    run()
