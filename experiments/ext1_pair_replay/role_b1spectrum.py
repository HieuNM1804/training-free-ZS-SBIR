"""Two-sided factorial diagnosis of B1 order and magnitude, not a retrieval method."""
from pathlib import Path
from . import role_b1inverse as inv
from .role_b1inverse import t,io,nt,pv,np,metric


def swap_order(a,b):
    # The first axis is the source of the permutation, the second of the levels.
    data = [a,b]
    idx = [x.argsort(dim=1,descending=True,stable=True) for x in data]
    levels = [x.gather(1,i) for x,i in zip(data,idx)]
    result = []
    for i in range(2):
        for j in range(2):
            v = t.empty_like(data[j]).scatter_(1,idx[i],levels[j])
            if i==j:
                assert t.equal(v,data[i])
            t.testing.assert_close(v.sort(1,descending=True).values,levels[j],atol=0,rtol=0)
            result.append(v)
    return result


def evaluate(scores,y,lab):
    rows = []
    diff = 0.
    counts = [(scores>1).sum().item(),(scores< -1).sum().item()]
    assert scores.isfinite().all()
    for j,v in enumerate(scores.split(64)):
        labels = y[64*j:64*j+len(v)]
        metrics = []
        for mk,pk in [(0,100),(200,200)]:
            a = metric.evaluate.batched_metrics(v,labels,lab,mk,pk)
            alt = metric.metrics.evaluate_batch([(v[-1],labels[-1])],lab,mk,pk)
            diff = max(diff,(a[-1]-alt[0]).abs().max().item())
            metrics.append(a)
        rows.append(t.cat(metrics,1))
    values = t.cat(rows).double()
    empty = y[values[:,2]==0].bincount(minlength=25)
    sums = t.zeros(25,4,dtype=t.double).index_add_(0,y,values)
    assert diff<1.e-6 and len(values)==14179
    return sums.numpy(),empty.numpy(),diff,counts,values[:,0].float().numpy()


@t.inference_mode()
def run(path=__file__,which=0):
    io.setup()
    t.set_num_threads(2)
    ref,c = nt.cached()
    q,g = c['q'].cuda(),c['g'].cuda()
    Q,F = c['W'].cuda()
    model = pv.rebuild(*c['W'])
    A = model.output_atoms
    b = inv.source(model,q).softmax(1)
    w = (100*(q@Q.T)).softmax(1).double()
    rg = g.double()@A.T
    rw = (100*(g@F.T)).softmax(1).double()
    query = swap_order(b,w)
    gallery = swap_order(rg,rw)
    _,lab,src = io.labels()
    y = lab[src]
    rows,empty,errors,counts,aps = [],[],[],[],[]
    for i,p in enumerate(query):
        raw = p@A
        norm = raw.norm(dim=1,keepdim=True)
        for j in range(2*which,2*which+2):
            if j==0:
                out = t.nn.functional.normalize(raw,dim=1).float()
                if i==0:
                    base = pv.query(model,q,601,30.)
                    assert (base-out).abs().max()<1.e-6
                    out = base
                X,Y = out,g
            else:
                X,Y = (p/norm if j==2 else p).float(),gallery[j].float()
            scores = t.cat([(h@Y.T).cpu() for h in X.split(64)])
            a,e,d,cl,ap = evaluate(scores,y,lab)
            rows.append(a)
            empty.append(e)
            errors.append(d)
            counts.append(cl)
            aps.append(ap)
            print(i,j,a.sum(0)/len(y),e.sum(),d,cl,flush=True)
            del scores
    np.savez_compressed(io.OUT/(Path(path).stem+'.npz'),sums=rows,empty=empty,ap=aps,err=errors,
                        which=which,clamp=counts,g=lab.numpy(),src=src.numpy(),ref=io.sha(io.OUT/'native_support.npz'),
                        code=io.sha(path),body=io.sha(__file__),inv=io.sha(inv.__file__),pv=io.sha(pv.__file__),
                        nt=io.sha(nt.__file__),ck=io.visual.CHECKPOINT_SHA,cache=ref['cache'],
                        evaluator=io.sha(metric.evaluate.__file__),gpu=t.cuda.get_device_name())


if __name__=='__main__':
    run()
