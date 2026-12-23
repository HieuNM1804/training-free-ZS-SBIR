"""Same source-balanced quartets, both query roles. Diagnostic after extraction only."""
from pathlib import Path
from .radial import io,torch as t,np
from . import native_ties as nt,refine_measure as rm,role_angular as ang,role_spectrum as spec

def draws(s,g):
    rng=np.random.default_rng(42);ids,w=np.unique(s,return_inverse=True)
    byclass=np.stack([np.where(g[ids]==k)[0] for k in range(25)])
    assert byclass.shape==(25,100)
    counts=np.bincount(w);base=counts.cumsum()-counts;idx=w.argsort(kind='stable')
    pairs=np.triu_indices(25,1);parts=[]
    for cl in pairs:
        j=rng.integers(100,size=(300,8192));h=byclass[cl[:,None],j]
        other=byclass[cl[:,None],(j+rng.integers(1,100,size=j.shape))%100]
        row=idx[base[h]+rng.integers(counts[h])]
        assert np.all(w[row]==h) and np.all(other!=h) and np.all(g[ids[other]]==cl[:,None])
        parts.append([t.from_numpy(x).long().cuda() for x in [row,h,other]])
    return ids,parts

def evaluate(K,parts):
    (i,a,b),(j,c,d)=parts
    rows=[]
    for l,r in [(a,c),(b,d)]:
        A,B,C,D=K[i,l],K[i,r],K[j,l],K[j,r]
        def win(x):return .5+.5*x.sign()
        v=t.stack([.5*(win(A-B)+win(D-C)),.5*(win(A-C)+win(D-B)),win((A+D)-(B+C))],2)
        rows.append(v.reshape(300,2,-1,3).mean(2).cpu().numpy())
    return np.stack(rows)

@t.inference_mode()
def run():
    io.setup();t.set_num_threads(3);r,c=nt.cached();T,mu=rm.bank(c)
    ck=next(Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32').rglob('ViT-B-32.pt'))
    assert io.sha(ck)==r['ck'];q,p=io.paths()
    A=ang.extract(ck,q,c['q']);B=ang.extract(ck,p,c['g'])
    ids,parts=draws(r['s'].astype(int),r['g']);B=B[:,ids];results=[]
    for sk,ph in [(0,0),(0,1),(1,0),(1,1)]:
        Q=spec.swap(A,T[0],mu,sk,1,1);G=spec.swap(B,T[1],mu,ph,1,1)
        K=t.cat([u@G.T for u in Q.split(64)]);assert K.min()>0
        results.append(evaluate(K.double().log(),parts));del Q,G,K
        print(sk,ph,results[-1].mean((1,2)),flush=True)
    for k in (1,2):results.append(evaluate(A[k].double()@B[k].double().T,parts))
    np.savez_compressed(io.OUT/'role_sourceorder.npz',scores=results,ck=io.sha(ck),code=io.sha(__file__),ang=io.sha(ang.__file__),spec=io.sha(spec.__file__),rm=io.sha(rm.__file__),ref=io.sha(io.OUT/'native_support.npz'),gpu=t.cuda.get_device_name())
if __name__=='__main__':run()
