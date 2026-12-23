"""Fixed B1 posterior. Decompose one photo's name responses before evaluating."""
from pathlib import Path
from .role_b1inverse import t,np,io,pv,nt,ec,metric,normalize
from . import role_b1spectrum as sp, role_b1inverse as inv


def center(x):
    return x-x.mean(1,keepdim=True)


def unit(x):
    return normalize(center(x),dim=1)


def inputs(q,g,W,model):
    p = inv.source(model,q).softmax(1)
    A = model.output_atoms
    u = p@A
    x = pv.query(model,q,601,30.)
    t.testing.assert_close(x,normalize(u,dim=1).float(),rtol=0,atol=1.e-6)
    B = g.double()@A.T
    R = (100*(g@W[1].cuda().T)).softmax(1).double()
    b,w = center(B),center(R)
    assert min(b.norm(dim=1).min(),w.norm(dim=1).min())>1.e-10
    verified = []
    for r in (B,R):
        v = center(r)
        check = r.mean(1,keepdim=True).T + (center(p[:128])@unit(r).T)*v.norm(dim=1)
        verified.append(float((check-p[:128]@r.T).abs().max()))
    assert max(verified)<1.e-6
    gallery = sp.swap_order(B,R)
    du = unit(p).float()
    states = [('base',x,g),('center',(p/u.norm(dim=1,keepdim=True)).float(),b.float())]
    states += [(format(k,'02b'),du,unit(r).float()) for k,r in enumerate(gallery)]
    states += [('recenter',p.float(),w.float()),('end',p.float(),R.float())]
    return states,verified


@t.inference_mode()
def run(path=__file__,part=0):
    io.setup()
    t.set_num_threads(2)
    ref,c = nt.cached()
    q,g = c['q'].cuda(),c['g'].cuda()
    states,checks = inputs(q,g,c['W'],pv.rebuild(*c['W']))
    tags,values,errors,bounds = [],[],[],[]
    for tag,X,Y in states[4*part:4*part+4]:
        scores = t.cat([(x@Y.T).cpu() for x in X.split(64)])
        lo,hi = scores.aminmax()
        assert -1<=lo<=hi<=1
        out,err = ec.assess(((j,scores[j:j+64]) for j in range(0,len(q),64)))
        tags.append(tag)
        values.append(out.astype('float32'))
        errors.append(err)
        bounds.append((float(lo),float(hi)))
        print(tag,out.astype(float).mean(0),int((out[:,2]==0).sum()),err,bounds[-1],flush=True)
        del scores
    _,lab,src = io.labels()
    np.savez_compressed(io.OUT/(Path(path).stem+'.npz'),tags=tags,values=values,errors=errors,
        bounds=bounds,part=part,check=checks,code=io.sha(path),body=io.sha(__file__),
        g=lab.numpy(),src=src.numpy(),ref=io.sha(io.OUT/'native_support.npz'),cache=ref['cache'],
        inv=io.sha(inv.__file__),sp=io.sha(sp.__file__),ec=io.sha(ec.__file__),
        nt=io.sha(nt.__file__),pv=io.sha(pv.__file__),ck=io.visual.CHECKPOINT_SHA,
        evaluator=io.sha(metric.evaluate.__file__),gpu=t.cuda.get_device_name())


if __name__=='__main__':
    run()
