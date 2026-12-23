"""Role-sensitive semantic measurements outside a fixed language frame. Analysis only."""
from pathlib import Path
from .radial import torch as t,io,np,metric
from . import native_ties as nt,refine_measure as rm,role_energyclamp as ec


def project(x,y,mu):
    mu = mu/mu.sum()
    x = x-mu@x
    y = y-mu@y
    X,Y = [mu.sqrt()[:,None]*m for m in (x,y)]
    # QR avoids squaring the condition number in the normal equations.
    q,r = t.linalg.qr(Y)
    target = q.T@X
    h = t.linalg.solve_triangular(r,target,upper=True)
    represented = (q@target)/mu.sqrt()[:,None]
    return x,y,represented-y,x-represented,h,r


def audit(frames,mu,imgs):
    x,y,g,n,h,r = frames
    w = mu/mu.sum()
    weighted = lambda m: m.T@(w[:,None]*m)
    spectra = t.linalg.svdvals(r).flip(0)
    assert spectra.min()>spectra.max()*len(x)*t.finfo(x.dtype).eps
    v = imgs.double()
    energy = lambda m: ((v@weighted(m))*v).sum(1)
    total,dy,eg,en = [energy(m) for m in (x,x-y,g,n)]
    assert dy.min()>0 and total.min()>0 and en.min()>=0
    test = v[:64]
    a = test@x.T
    b = (test@h.T)@y.T
    err = t.stack([(y.T@(w[:,None]*n)).abs().amax(), (dy-eg-en).abs().max(),
                   (x-y-g-n).abs().max(),(a-b-test@n.T).abs().max(),
                   ((w@(x-y))).abs().max(),(a-test@(y+g+n).T).abs().max()])
    assert err.max()<1.e-9
    return t.stack([total,dy,eg,en,en/dy,en/total,(v@h.T).norm(dim=1)],1),spectra,err


def encode(v,basis,mu,h=None):
    if h is not None:
        # The omitted text mean is constant over words and cancels.
        v = (v.double()@h.T).float()
    return rm.embed(v,basis.contiguous(),mu,False)


@t.inference_mode()
def run(path=__file__,idx=0):
    io.setup()
    t.set_num_threads(2)
    ref,c = nt.cached()
    E,mu = rm.bank(c)
    x,y = E[idx],E[1-idx]
    v = c[['q','g'][idx]].cuda()
    frames = project(x.double(),y.double(),mu.double())
    stats,spec,error = audit(frames,mu.double(),v)
    _,y0,g,n,h,_ = frames
    fixed = rm.embed(c[['g','q'][idx]].cuda(),y,mu,False)
    print('energy',idx,stats.mean(0).tolist(),'singular',spec[0].item(),spec[-1].item(),error.tolist(),flush=True)
    _,lab,src = io.labels()
    target = lab[src]
    sums,ap,check,empty = [],[],[],[]
    for name,basis,proj in [('Y',y,None),('G',(y0+g).float(),None),('N',(y.double()+n).float(),None),('X',x,None)]:
        test = encode(v,basis,mu,proj)
        Q,M = (test,fixed) if idx==0 else (fixed,test)
        assert len(Q)==14179 and len(M)==17100
        batch = ((l,(Q[l:l+64]@M.T).cpu()) for l in range(0,len(Q),64))
        a,e = ec.assess(batch)
        sums.append(np.stack([a[target.numpy()==j].astype(float).sum(0) for j in range(25)]))
        ap.append(a[:,0].astype('float32'))
        check.append(e)
        empty.append(np.bincount(target.numpy()[a[:,2]==0],minlength=25))
        print(idx,name,a.astype(float).mean(0),e,flush=True)
        del test,Q,M
    np.savez_compressed(io.OUT/(Path(path).stem+'.npz'),idx=idx,sums=sums,ap=ap,err=check,empty=empty,
                        totals=stats[:,:4].sum(0).cpu().numpy(),trace=stats[:,4:].float().cpu().numpy(),
                        spec=spec.cpu().numpy(),check=error.cpu().numpy(),src=src.numpy(),g=lab.numpy(),
                        code=io.sha(path),body=io.sha(__file__),rm=io.sha(rm.__file__),nt=io.sha(nt.__file__),
                        ec=io.sha(ec.__file__),ck=io.visual.CHECKPOINT_SHA,cache=ref['cache'],
                        ref=io.sha(io.OUT/'native_support.npz'),gpu=t.cuda.get_device_name())


if __name__=='__main__':
    run()
