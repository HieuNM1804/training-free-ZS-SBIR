"""Minimal contractive code preserving both roles' linear evidence. One descriptor."""
from pathlib import Path
from .radial import torch as t, np, io,metric
from . import native_ties as nt,refine_measure as rm,role_reindex as re


def geometry(text,prior,perm):
    prior = prior/prior.sum()
    u = prior.sqrt()[:,None]
    a,b = text.unbind()
    paired = t.cat([a,b[perm]],dim=1)
    centered = (paired-prior@paired)*u
    q,r = t.linalg.qr(centered)
    s = t.linalg.svdvals(r)
    assert s[-1]>s[0]*len(text[0])*t.finfo(q.dtype).eps
    proj = t.cat([u,q],1)
    ortho = (proj.T@proj-t.eye(proj.size(1),device=u.device)).abs().max()
    reco = (proj@(proj.T@centered)-centered).abs().max()
    left = q[:,:a.size(1)]
    right = t.linalg.qr(centered[:,a.size(1):])[0]
    angles = t.linalg.svdvals(left.T@right)
    return proj,paired,r,s,angles,t.stack([ortho,reco])


def encode(images,table,prior,proj,paired,r):
    ars,vals,checks = [],[],[]
    coeff = (prior.float().min()/prior.float()).sqrt()
    mean = prior@paired
    for j,v in enumerate(images.split(512)):
        pr = (100*(v@table.T)+prior.float().log()).softmax(1)
        z = (pr*coeff.float()).double()
        h = z@proj
        v2 = z.square().sum(1)
        retained = (h[:,1:]).square().sum(1)
        rem = v2-h.square().sum(1)
        den = retained+rem
        vals.append(t.stack([v2,retained/den.clamp_min(1.e-30),rem],1))
        probe = h[:,1:]@r/prior.min().sqrt()
        expected = pr.double()@(paired-mean)
        checks.append(t.stack([(probe-expected).abs().max(),(h[:,0]-prior.min().sqrt()).abs().max(),
                               (-rem).clamp_min(0).max(),(h.norm(dim=1)-1).clamp_min(0).max()]))
        ars.append(h.float())
    return t.cat(ars),t.cat(vals),t.stack(checks).amax(0)


def bound(scores,hit):
    # Extreme resolutions of evaluator ties. The positive float key fits int32 even when doubled.
    key = ((scores+1)*.5).clamp(t.finfo(scores.dtype).eps,1).contiguous()
    val = key.view(t.int32)*2
    ranks = t.arange(1,key.shape[1]+1,device=scores.device,dtype=t.double)
    def at(order):
        ok = hit.gather(1,order)
        return ((ok.cumsum(1)/ranks)*ok).sum(1)/ok.sum(1)
    return t.stack([at((val+flag.int()).argsort(1,descending=True)) for flag in (~hit,hit)],1)


def assess(Q,G,lab,src):
    y = lab[src]
    limits = []
    gallery = lab.cuda()
    def batches():
        for l,v in enumerate(Q.split(64)):
            k = 64*l
            scores = v@G.T
            assert scores.abs().amax()<=1.000001
            limits.append(bound(scores,y[k:k+len(v),None].cuda()==gallery))
            yield k,scores.cpu()
    sums,err = re.assess(batches(),src,lab,y)
    limits = t.cat(limits).cpu()
    lohi = t.zeros(25,2,dtype=t.double).index_add_(0,y,limits).numpy()
    return sums,lohi,err


@t.inference_mode()
def run(path=__file__,control=False):
    io.setup()
    t.set_num_threads(2)
    ref,c = nt.cached()
    E,mu = rm.bank(c)
    pri = mu.double()
    pri /= pri.sum()
    perm = np.arange(len(pri))
    if control:
        rng = np.random.default_rng(42)
        for part in (perm[:601],perm[601:]):
            rng.shuffle(part)
    idx = t.from_numpy(perm).to(mu.device)
    assert t.equal(mu,mu[idx])
    proj,paired,r,s,ang,e = geometry(E.double(),pri,idx)
    print('role frame',control,proj.shape,s[[0,-1]].tolist(),ang[[0,-1]].tolist(),e.tolist(),flush=True)
    # Normalize only the text geometry. The original float32 prior remains in both logits.
    assert t.equal(pri.float(),mu)
    Q,qtrace,qe = encode(c['q'].cuda(),E[0],pri,proj,paired,r)
    G,gtrace,ge = encode(c['g'].cuda(),E[1],pri,proj,paired,r)
    assert Q.shape==(14179,1025) and G.shape==(17100,1025)
    errors = t.stack([qe,ge])
    print('checks',errors.tolist(),qtrace.mean(0).tolist(),gtrace.mean(0).tolist(),flush=True)
    assert errors.max()<2.e-6 and e.max()<1.e-8
    _,lab,src = io.labels()
    sums,limits,ev = assess(Q,G,lab,src)
    print('metrics',sums.sum(0)/np.array([14179,14179,2500,14179,14179]),limits.sum(0)/14179,ev,flush=True)
    np.savez_compressed(io.OUT/(Path(path).stem+'.npz'),control=control,seed=42,sums=sums,limits=limits,
                        mass=t.stack([qtrace.mean(0),gtrace.mean(0)]).cpu().numpy(),
                        ratio=t.cat([qtrace[:,1],gtrace[:,1]]).float().cpu().numpy(),spec=s.cpu().numpy(),
                        angle=ang.cpu().numpy(),err=ev,checks=errors.cpu().numpy(),e=e.cpu().numpy(),
                        src=src.numpy(),g=lab.numpy(),code=io.sha(path),body=io.sha(__file__),
                        rm=io.sha(rm.__file__),nt=io.sha(nt.__file__),re=io.sha(re.__file__),
                        ev=io.sha(metric.evaluate.__file__),ck=io.visual.CHECKPOINT_SHA,cache=ref['cache'],
                        ref=io.sha(io.OUT/'native_support.npz'),gpu=t.cuda.get_device_name())


if __name__=='__main__':
    run()
