"""Independent KD-SBIR check on all queries, deterministic ordinal scores preserve raw ranking."""
from ce_read import *

@t.inference_mode()
def run(j):
    V,m,F,A,G,T,Q,B=load(j)
    L,Y=target(j)
    ix=context(G)
    W=t.zeros((len(G),len(G)),device=G.device).scatter_(1,ix,1./ix.shape[1])
    M=W@post(G,T)
    del W
    mat=M.square()
    mat.div_(mat.sum(1,keepdim=True))
    del M
    base=np.load(f'ce_apbase{j}.npz')
    power=np.load(f'ce_apminimal{j}.npz')
    assert np.array_equal(Y.cpu().numpy(),base['y'])
    parts=[]; ref=[]
    for i in range(0,len(Q),128):
        s=post(Q[i:i+128],T)@mat.T
        ref.append(metric(s,L,Y[i:i+128],j).cpu())
        rank=s.argsort(dim=1,descending=True,stable=True).argsort(dim=1)
        r=(1.-(rank.float()+1)/(len(G)+1)).cpu()
        assert (r.sort(1).values.diff(dim=1)>0).all()
        parts.append(metrics.evaluate_batch(list(zip(r,Y[i:i+128].cpu())),L.cpu(),None if j=='1' else 200,100 if j=='1' else 200)*100)
    d=t.cat(parts).numpy().astype(float)
    raw=t.cat(ref).numpy()[:,:2]
    err=np.max(abs(d-raw),0)
    prev=abs(d-power['qg'][:,:2])
    print(j,'maxerr',err,flush=True)
    assert err.max()<0.001
    out={'n':len(Q),'g':len(G),'official':d.mean(0).tolist(),'max_abs_diff':err.tolist(),'vs_cache_max':prev.max(0).tolist(),'vs_cache_avg':prev.mean(0).tolist()}
    for k in ['fp','old','p376','lex2native','lex2fp']:
        out[k]=ci(d[:,0]-base[k][:,0],base['y'])
    M=np.load(f'ce_apread{j}.npz')['qg_native']
    out['vs_plain']=ci(d[:,0]-M[:,0],base['y'])
    out['vs_clip']=ci(d[:,0]-power['ag'][:,0],base['y'])
    out['ideal_switch']={k:float(np.maximum(d[:,0],base[k][:,0]).mean()) for k in ['old','p376','qe','fp']}
    save('ce_plaincheck',j,out)
init()
for j in '12':run(j)
print('DONE')
