"""Replay locked z and B1 for three illustrations. No new retrieval settings."""
from pathlib import Path
from .role_b1inverse import t, np, io, metric, nt, pv, source
from . import refine_measure as rm

# Existing z AP nearest the class median for windmill, horse, ray (zero-based).
QUERIES = [13437, 4893, 6628]


@t.inference_mode()
def run():
    io.setup()
    ref,c = nt.cached()
    T,mu = rm.bank(c)
    q,g = c['q'].cuda(),c['g'].cuda()
    Q,G = rm.embed(q,T[0],mu,False),rm.embed(g,T[1],mu,False)
    model = pv.rebuild(*c['W'])
    B = pv.query(model,q,601,30.)
    def score(X,Y):
        return t.stack([(X[j//64*64:j//64*64+64] @ Y.T)[j%64].cpu() for j in QUERIES])
    z,base = score(Q,G),score(B,g)
    pb = source(model,q[QUERIES]).softmax(1)
    assert t.allclose(t.nn.functional.normalize(pb@model.output_atoms,dim=1).float(),B[QUERIES],atol=1.e-6)
    # Only for explanation, after all scores are fixed.
    names,lab,src = io.labels()
    y = lab[src[QUERIES]]
    paths = io.paths()
    px = [io.Pixels(io.CACHE/'pixels',rows) for rows in paths]
    out = dict(queries=QUERIES,names=names,y=y.numpy(),b1p=pb.cpu().numpy(),
               code=io.sha(__file__),cache=ref['cache'],ck=io.visual.CHECKPOINT_SHA,
               module=io.sha(rm.__file__),b1=io.sha(pv.__file__),inv=io.sha(Path(__file__).with_name('role_b1inverse.py')),
               ev=io.sha(metric.metrics.__file__),seed=42,gpu=t.cuda.get_device_name())
    orders = []
    for key,scores in [('Z',z),('B',base)]:
        out[key] = metric.metrics.evaluate_batch(list(zip(scores,y,strict=True)),lab,0,100).numpy()
        vals,order = ((scores+1.)*.5).clamp(min=t.finfo(t.float32).eps,max=1.).topk(len(lab),1)
        orders.append(order)
        print(key,out[key],flush=True)
    for h,j in enumerate(QUERIES):
        order = orders[0][h]
        hit = lab[order]==y[h]
        ids = t.stack([order[hit][0],order[~hit][0],src[j],orders[1][h,0]])
        logits = []
        for k,entries in enumerate(([j],ids.tolist())):
            # Read the same 512-row panels as rm.embed so even the GEMM shape agrees.
            X = (q,g)[k]
            for idx in entries:
                part = X[idx//512*512:idx//512*512+512]
                a = 100*(part@T[k].T)[idx%512]
                pred = (a+mu.log()).softmax(0)*(mu.min()/mu).sqrt()
                t.testing.assert_close(pred,(Q,G)[k][idx],rtol=2.e-5,atol=1.e-7)
                logits.append(a.cpu())
        prod = (Q[j]*G[ids]).double().sum(1).cpu()
        # The benchmark keeps the original 33,121-term FP32 GEMM. Also export
        # the FP64 sum of products to measure the accumulation error explicitly.
        t.testing.assert_close(prod,z[h,ids].double(),rtol=1.e-4,atol=1.e-9)
        data = dict(ids=ids,labels=lab[ids],logits=t.stack(logits),
                    ranks=t.stack([ordr[h].argsort()[ids]+1 for ordr in orders]),
                    scores=t.stack([z[h,ids],base[h,ids]]),prod=prod,
                    rgb=t.stack([px[0][j]]+[px[1][i] for i in ids.tolist()]))
        print(j,[names[int(i)] for i in lab[ids]],data['ranks'],data['scores'],flush=True)
        for key,v in data.items():
            out[key+str(h)] = v.numpy()
    np.savez_compressed(io.OUT/(Path(__file__).stem+'.npz'),**out)


if __name__=='__main__':
    run()
