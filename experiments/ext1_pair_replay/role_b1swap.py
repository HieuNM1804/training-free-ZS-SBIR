"""Training-free exchange information on the 601 Open Images names."""
from pathlib import Path
from .role_b1inverse import t,np,io,metric,nt,ec,normalize


def features(logits,pair):
    n = logits.size(1)
    x = logits.double()
    prob = x.softmax(1)
    dp = prob.unsqueeze(2)-prob.unsqueeze(1)
    dl = x.unsqueeze(2)-x.unsqueeze(1)
    A = dl.sign()*(dp*dl).clamp_min(0).sqrt()
    sq = (n*prob*x).sum(1)-x.sum(1)
    h2 = A.square().sum((1,2))/2
    norm = h2.sqrt()
    unit = A/t.where(norm>0,norm,1.)[:,None,None]
    edge = unit[:,pair[0],pair[1]]
    u = unit.sum(2)/(n**.5)
    a = prob.sqrt()
    root = normalize(a-a.mean(1,keepdim=True),dim=1)
    errors = t.stack([(sq-h2).abs().max(),(u.square().sum(1)-1).clamp_min(0).max(),
                      (edge.square().sum(1)-(norm>0).double()).abs().max()])
    return edge,u,root,errors


def audit(x,pair):
    n = x.shape[1]
    a,b,c,_ = features(x,pair)
    v = (b[:,pair[0]]-b[:,pair[1]])/n**.5
    root = (c[:,pair[0]]-c[:,pair[1]])/n**.5
    p = x.double().softmax(1)
    dif = p[:,pair[0]]-p[:,pair[1]]
    return t.stack([(b@b.T-v@v.T).abs().max(),((a-v)@v.T).abs().max(),
                    (c@c.T-root@root.T).abs().max(),(dif@dif.T-n*(p@p.T)+1).abs().max()])


def stream(x,pair,store=None):
    checks,us,roots = [],[],[]
    for l in range(0,len(x),32):
        e,u,r,test = features(x[l:l+32],pair)
        checks.append(test)
        us.append(u)
        roots.append(r)
        if store is not None:
            store[l:l+len(e)].copy_(e)
    return t.cat(us),t.cat(roots),t.stack(checks).amax(0)


def summary(v):
    rem = 1-v.square().sum(1)
    return t.stack([rem.min(),rem.median(),rem.mean(),rem.max()])


def evaluate(scores):
    lo,hi = scores.aminmax()
    assert -1<=lo<=hi<=1 and scores.device.type=='cpu'
    return ec.assess(((j,scores[j:j+64]) for j in range(0,len(scores),64)))


@t.inference_mode()
def run(path=__file__,part=0):
    io.setup()
    t.set_num_threads(2)
    ref,c = nt.cached()
    W = c['W'].cuda()
    assert W.shape==(2,601,512)
    x,y = [100*(c[k].cuda()@w.T) for k,w in zip(('q','g'),W)]
    pair = t.triu_indices(601,601,1,device='cuda')
    proof = t.stack([audit(z[:12],pair) for z in (x,y)])
    assert proof.max()<1.e-8
    print('proof',proof.cpu().tolist(),flush=True)
    n = pair.size(1)
    assert n==180300
    bank = None if part else t.empty(len(x),n,dtype=t.float32,device='cuda')
    uq,hq,e1 = stream(x,pair,bank)
    print('queries',summary(uq).tolist(),flush=True)
    rows = []
    if not part:
        # Retain the query matrix only for the blockwise dot products.
        # Each vector is a deterministic function of one image and the text matrix.
        scores = t.empty(len(x),len(y),dtype=t.float32,device='cpu')
        u,checks = [],[]
        for start in range(0,len(y),256):
            g = y[start:start+256]
            batch = t.empty(len(g),n,dtype=t.float32,device='cuda')
            a,_,e = stream(g,pair,batch)
            u.append(a)
            checks.append(e)
            scores[:,start:start+len(g)] = (bank@batch.T).cpu()
            if start%4096==0:
                print('gallery',start,float(t.cuda.max_memory_allocated()/1.e9),flush=True)
            del batch
        ug,e2 = t.cat(u),t.stack(checks).amax(0)
        del bank
        rows.append(('swap',*evaluate(scores)))
        del scores
    else:
        ug,hg,e2 = stream(y,pair)
        for tag,Q,G in [('project',uq,ug),('root',hq,hg)]:
            v = G.float()
            sim = t.cat([(q@v.T).cpu() for q in Q.float().split(64)])
            rows.append((tag,*evaluate(sim)))
            del sim
    checks = t.stack([e1,e2])
    assert checks.max()<1.e-8
    for tag,data,err in rows:
        print(tag,data.astype(float).mean(0),int((data[:,2]==0).sum()),err,flush=True)
    _,lab,src = io.labels()
    np.savez_compressed(io.OUT/(Path(path).stem+'.npz'),part=part,proof=proof.cpu().numpy(),
        checks=checks.cpu().numpy(),rem=t.stack([summary(uq),summary(ug)]).cpu().numpy(),
        tags=[a for a,_,_ in rows],values=np.stack([v for _,v,_ in rows]),
        errors=[e for _,_,e in rows],memory=t.cuda.max_memory_allocated(),src=src.numpy(),g=lab.numpy(),
        nt=io.sha(nt.__file__),ec=io.sha(ec.__file__),inv=io.sha(Path(__file__).with_name('role_b1inverse.py')),
        gpu=t.cuda.get_device_name(),ck=io.visual.CHECKPOINT_SHA,ref=io.sha(io.OUT/'native_support.npz'),
        cache=ref['cache'],body=io.sha(__file__),code=io.sha(path),evaluator=io.sha(metric.evaluate.__file__))


if __name__=='__main__':
    run()
