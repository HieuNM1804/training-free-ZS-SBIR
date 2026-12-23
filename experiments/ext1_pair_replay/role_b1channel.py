"""Isolate decoding and source inference in B1 vs W0, no combination of scores."""
from .role_b1inverse import t,io,np,metric,nt,pv,ec,normalize
from . import role_b1inverse as inv
from pathlib import Path


def entropy(x):
    return -t.special.xlogy(x.double(),x.double()).sum(1)


def identity(P,A,G):
    shape = P@A
    norm = shape.norm(dim=1,keepdim=True)
    return normalize(shape,dim=1)@G.T,(P@(A@G.T))/norm


@t.inference_mode()
def run(path=__file__,role=0):
    io.setup()
    t.set_num_threads(2)
    ref,c = nt.cached()
    q,g = c['q'].cuda(),c['g'].cuda()
    Q,F = c['W'].cuda()
    assert Q.shape==F.shape==(601,512)
    model = pv.rebuild(*c['W'])
    b = inv.source(model,q).softmax(1)
    w = (100*(q@Q.T)).softmax(1)
    prob = [b,w.double()][role]
    features = t.stack([entropy(b),entropy(w),b.amax(1),w.amax(1),
                        (b.argmax(1)==w.argmax(1)).double()],1)
    x,y = identity(prob[:128],model.output_atoms,g[:512].double())
    err = (x-y).abs().max()
    assert err<1.e-10
    vec = normalize(prob@model.output_atoms,dim=1).float()
    if role==0:
        base = pv.query(model,q,601,30.)
        assert (base-vec).abs().amax()<1.e-6
        vec = base
    out,err2 = [],[]
    for tag,X,Y in [('B1',vec,g),('W0',prob.float(),(100*(g@F.T)).softmax(1))]:
        rows = ((l,(X[l:l+64]@Y.T).cpu()) for l in range(0,len(X),64))
        s,e = ec.assess(rows)
        out.append(s)
        err2.append(e)
        print(role,tag,s.astype(float).mean(0),e,flush=True)
    _,lab,src = io.labels()
    target = lab[src]
    sums = np.stack([np.stack([a[target.numpy()==j].astype(float).sum(0) for j in range(25)]) for a in out])
    stats = t.stack([features[target==j].sum(0) for j in range(25)]).cpu().numpy()
    empty = np.stack([np.bincount(target.numpy()[a[:,2]==0],minlength=25) for a in out])
    np.savez_compressed(io.OUT/(Path(path).stem+'.npz'),sums=sums,feat=stats,empty=empty,
                        ap=np.stack(out)[:,:,0].astype('float32'),err=err2,role=role,check=float(err),
                        g=lab.numpy(),src=src.numpy(),ref=io.sha(io.OUT/'native_support.npz'),
                        code=io.sha(path),body=io.sha(__file__),inv=io.sha(inv.__file__),pv=io.sha(pv.__file__),
                        nt=io.sha(nt.__file__),ec=io.sha(ec.__file__),ck=io.visual.CHECKPOINT_SHA,
                        cache=ref['cache'],evaluator=io.sha(metric.evaluate.__file__),gpu=t.cuda.get_device_name())


if __name__=='__main__':
    run()
