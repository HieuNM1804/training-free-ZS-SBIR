"""Label-blind, fixed omissions of extended names only. Not an ensemble."""
from pathlib import Path
from .role_b1inverse import t,np,io,metric,nt,ec
from . import refine_measure as rm


def panels(seed):
    assert seed in (43,44)
    z = np.random.default_rng(seed).permutation(32520)%8
    ids = np.r_[np.full(601,-1),z]
    assert (np.bincount(ids[601:])==4065).all()
    return ids


@t.inference_mode()
def run(path=__file__,seed=43):
    io.setup()
    t.set_num_threads(2)
    ref,c = nt.cached()
    bank,prior = rm.bank(c)
    folds = panels(seed)
    assert bank.shape==(2,len(folds),512) and (folds[:601]==-1).all()
    images = [c['q'].cuda(),c['g'].cuda()]
    # Indices are sampled before reference to the annotation mapping.
    allx = [rm.embed(v[:32],table,prior,True).double() for v,table in zip(images,bank)]
    sums,zero,errors,check = [],[],[],[]
    for k in range(8):
        keep = t.from_numpy(folds!=k).cuda()
        T,mu = bank[:,keep],prior[keep]
        assert t.equal(T[:,:601],bank[:,:601]) and T.size(1)==29056
        reps = []
        for i,v in enumerate(images):
            z = rm.embed(v,T[i],mu,False)
            prev = allx[i][:,keep]
            target = prev/prev.sum(1,keepdim=True)*(mu.min()/mu).double().sqrt()
            gap = float((z[:32].double()-target).abs().max())
            assert gap<1.e-4
            check.append(gap)
            reps.append(z)
        Q,G = reps
        mat = t.cat([(q@G.T).cpu() for q in Q.split(64)])
        assert mat.isfinite().all() and mat.min()>=0 and mat.max()<=1
        out,e = ec.assess(((j,mat[j:j+64]) for j in range(0,len(Q),64)))
        _,lab,src = io.labels()
        y = lab[src].numpy()
        totals = np.stack([out[y==a].astype(float).sum(0) for a in range(25)])
        sums.append(totals)
        zero.append(np.bincount(y[out[:,2]==0],minlength=25))
        errors.append(e)
        print(seed,k,totals.sum(0)/len(y),max(check),e,flush=True)
        del Q,G,mat,reps,z
    np.savez_compressed(io.OUT/(Path(path).stem+'.npz'),seed=seed,ids=folds,sums=sums,empty=zero,
        src=src.numpy(),g=lab.numpy(),check=check,errors=errors,nt=io.sha(nt.__file__),
        rm=io.sha(rm.__file__),ec=io.sha(ec.__file__),inv=io.sha(Path(__file__).with_name('role_b1inverse.py')),
        code=io.sha(path),body=io.sha(__file__),ck=io.visual.CHECKPOINT_SHA,cache=ref['cache'],
        ref=io.sha(io.OUT/'native_support.npz'),gpu=t.cuda.get_device_name(),evaluator=io.sha(metric.evaluate.__file__))


if __name__=='__main__':
    run()
