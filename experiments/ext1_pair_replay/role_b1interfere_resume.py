"""Replay the three official tests. Inspect double ranks separately from TorchMetrics."""
from pathlib import Path
from . import role_b1interfere as base
from .role_b1interfere import t,io,nt,ec,metric,np,encode,measure,diagnostic


def double_audit(mat):
    # Only for measuring ties. The official evaluator casts transformed scores to float32.
    _,lab,src = io.labels()
    y = lab[src]
    values,err,gap = [],0.,0.
    for j,part in enumerate(mat.split(64)):
        truth = y[64*j:64*j+len(part)]
        columns = []
        for mk,pk in ((0,100),(200,200)):
            batch = metric.evaluate.batched_metrics(part,truth,lab,mk,pk)
            score = (part[-1]+1.)*.5
            relevant = (lab==truth[-1])
            indices = score.topk(mk or len(lab)).indices
            where = relevant[indices].nonzero().flatten()+1
            ap = ((1+t.arange(len(where),dtype=t.double))/where).mean() if len(where) else 0.
            precision = relevant[score.topk(pk).indices].double().mean()
            independent = t.tensor([ap,precision],dtype=t.double)
            err = max(err,float((independent-batch[-1]).abs().max()))
            orig = metric.metrics.evaluate_batch([(part[-1],truth[-1])],lab,mk,pk)[0]
            gap = max(gap,float((orig-batch[-1]).abs().max()))
            columns.append(batch)
        values.append(t.cat(columns,1))
    assert err<1.e-6
    return t.cat(values).numpy(),err,gap


@t.inference_mode()
def run():
    io.setup()
    t.set_num_threads(2)
    ref,c = nt.cached()
    w = c['W'].cuda()
    perm = t.randperm(601,generator=t.Generator().manual_seed(42)).cuda()
    features,diag,checks = [],[],[]
    for j,x in enumerate([c['q'].cuda(),c['g'].cuda()]):
        native = (100*(x@w[j].T)).softmax(1).double()
        z,err,peak = encode(x.double(),w.double(),perm)
        z['own'] = measure(x.double()@w[j].double().T)[0]
        z = {k:v.softmax(1) for k,v in z.items()}
        z['native'] = native
        diag.append(np.stack([diagnostic(h,native) for h in z.values()]))
        features.append(z)
        checks.append([err,peak])
    tags,values,errors,zeros = [],[],[],[]
    for a,b,k in (('test','test','mvp'),('own','own','own'),('test','own','query'),('test','test','double')):
        X,Y = features[0][a],features[1][b]
        if k!='double':
            X,Y = X.float(),Y.float()
        mat = t.cat([(v@Y.T).cpu() for v in X.split(64)])
        lo,hi = mat.aminmax()
        assert 0<=lo<=hi<=1.000001
        flat = int((((mat+1.)*.5)==.5).sum())
        if k=='double':
            out,err,gap = double_audit(mat)
            print('max change vs float-cast on audit rows',gap,flush=True)
        else:
            out,err = ec.assess(((j,mat[j:j+64]) for j in range(0,len(X),64)))
        tags.append(k)
        values.append(out.astype('float32'))
        errors.append(err)
        zeros.append(flat)
        print(k,out.astype(float).mean(0),int((out[:,2]==0).sum()),err,flat,flush=True)
        del mat
    _,lab,src = io.labels()
    np.savez_compressed(io.OUT/(Path(__file__).stem+'.npz'),part=0,tags=tags,values=values,
        errors=errors,zero=zeros,checks=checks,diag=diag,names=list(z),perm=perm.cpu().numpy(),cast_gap=gap,
        g=lab.numpy(),src=src.numpy(),code=io.sha(__file__),body=io.sha(base.__file__),
        ref=io.sha(io.OUT/'native_support.npz'),nt=io.sha(nt.__file__),ec=io.sha(ec.__file__),
        inv=io.sha(Path(__file__).with_name('role_b1inverse.py')),cache=ref['cache'],
        ck=io.visual.CHECKPOINT_SHA,evaluator=io.sha(metric.evaluate.__file__),gpu=t.cuda.get_device_name())


if __name__=='__main__':
    run()
