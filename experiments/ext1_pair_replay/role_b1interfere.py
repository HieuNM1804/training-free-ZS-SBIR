"""Single-image positive name test with a measured direction of prompt change."""
from pathlib import Path
from .role_b1inverse import t,np,io,metric,nt,ec


def center(x):
    return x-x.mean(dim=1,keepdim=True)


def measure(y,v=None):
    n = y.shape[1]
    assert y.ndim==2 and n>=4 and y.dtype==t.double
    q = center(y)
    eps = t.finfo(y.dtype).eps
    tiny = t.finfo(y.dtype).tiny
    tol = n*eps
    scale = lambda a: a.norm(dim=1,keepdim=True)
    diagonal = t.full_like(y,1-1/n)
    if v is not None:
        w = center(v)
        norm = scale(w)
        d = t.where(norm>tol*scale(v),w/norm.clamp_min(tiny),0.)
        q = q-d*(q*d).sum(dim=1,keepdim=True)
        diagonal = diagonal-d.square()
    rem = scale(q)
    z = t.where(rem>tol*scale(y),q/rem.clamp_min(tiny),0.)
    ratio = t.where(diagonal>tol,z.clamp_min(0).square()/diagonal.clamp_min(tol),0.)
    assert ratio.max()<=1+tol
    gain = -(n/2)*t.log1p(-ratio.clamp_max(1-eps))
    return gain,ratio


def encode(x,W,perm):
    D,F = W
    a,b = x@D.T,x@F.T
    v = a-b
    c = (a+b)/2
    gain,r = measure(a,v)
    check = (gain-measure(b,v)[0]).abs().max()
    assert check<1.e-8 and r.max()<1-1.e-8
    out = dict(test=gain,mean=measure(c)[0],shuffle=measure(c,v[:,perm])[0])
    return out,float(check),float(r.max())


def diagnostic(h,native):
    pk = h.amax(1)
    entropy = -t.special.xlogy(h,h).sum(1)
    radius = center(h).norm(dim=1)
    agree = (h.argmax(1)==native.argmax(1)).double()
    return t.stack([pk,entropy,radius,agree],1).mean(0).cpu().numpy()


@t.inference_mode()
def run(path=__file__,part=0):
    io.setup()
    t.set_num_threads(2)
    ref,c = nt.cached()
    w = c['W'].cuda()
    assert w.shape==(2,601,512)
    perm = t.randperm(601,generator=t.Generator().manual_seed(42)).cuda()
    features,diag,checks = [],[],[]
    for j,x in enumerate([c['q'].cuda(),c['g'].cuda()]):
        native = (100*(x@w[j].T)).softmax(1).double()
        z,err,peak = encode(x.double(),w.double(),perm)
        z['own'] = measure(x.double()@w[j].double().T)[0]
        z = {k:v.softmax(1) for k,v in z.items()}
        z['native'] = native
        for v in z.values():
            assert v.isfinite().all() and (v.sum(1)-1).abs().max()<1.e-6
        diag.append(np.stack([diagnostic(h,native) for h in z.values()]))
        features.append(z)
        checks.append([err,peak])
        print(j,list(z),checks[-1],diag[-1][:,0],flush=True)
    tests = (('test','test','mvp'),('own','own','own'),('test','own','query'),('test','test','double'))
    controls = (('mean','mean','mean'),('shuffle','shuffle','shuffle'),('own','test','gallery'),
                ('native','native','native'))
    tags,values,errors,zeros = [],[],[],[]
    for a,b,k in (tests,controls)[part]:
        X,Y = features[0][a],features[1][b]
        if k!='double':
            X,Y = X.float(),Y.float()
        mat = t.cat([(v@Y.T).cpu() for v in X.split(64)])
        lo,hi = mat.aminmax()
        assert 0<=lo<=hi<=1.000001
        flat = int((((mat+1.)*.5)==.5).sum())
        out,err = ec.assess(((j,mat[j:j+64]) for j in range(0,len(X),64)))
        tags.append(k)
        values.append(out.astype('float32'))
        errors.append(err)
        zeros.append(flat)
        print(k,out.astype(float).mean(0),int((out[:,2]==0).sum()),err,flat,flush=True)
        del mat
    _,lab,src = io.labels()
    np.savez_compressed(io.OUT/(Path(path).stem+'.npz'),part=part,tags=tags,values=values,
        errors=errors,zero=zeros,checks=checks,diag=diag,names=list(z),perm=perm.cpu().numpy(),
        g=lab.numpy(),src=src.numpy(),code=io.sha(path),body=io.sha(__file__),
        ref=io.sha(io.OUT/'native_support.npz'),nt=io.sha(nt.__file__),ec=io.sha(ec.__file__),
        inv=io.sha(Path(__file__).with_name('role_b1inverse.py')),cache=ref['cache'],
        ck=io.visual.CHECKPOINT_SHA,evaluator=io.sha(metric.evaluate.__file__),gpu=t.cuda.get_device_name())


if __name__=='__main__':
    run()
