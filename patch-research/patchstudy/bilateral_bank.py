"""Re-use the original FP scores and reconstruct both sides from pixels for validation."""
from bilateral_encode import encode,paths,Images,t,np,save,verified,time
from direct_ablation import main,earlier,grade,deltas,record
from direct_core import labels,interval


def load_bank(j):
    sha={}
    enc=earlier(j,sha,'bilateral_encode')
    sk=earlier(j,sha,'marginal_encode')
    prior=earlier(j,sha,'self_grade')
    def get(f,log,expect):
        name=f+j+('.npy' if f in ('ce_tokens','photo') else '.npz')
        sha[name]=verified((name,log))
        assert sha[name]==expect
        return np.load(name)
    a,b='ce_tokens'+j+'.npy','photo'+j+'.npy'
    assert sk['inputs'][a]==prior['inputs'][a] and enc['inputs'][b]==prior['inputs'][b]
    u=t.tensor(get('ce_tokens','ce_tokens',sk['inputs'][a]),device='cuda')
    h=t.tensor(get('photo','gallery_fp',enc['inputs'][b]).T.copy(),device='cuda')
    with get('marginal','marginal_encode',sk['sha']) as s:
        q=(u[:,0].contiguous(),u[:,1:].contiguous(),*[t.tensor(s[k],device='cuda') for k in ('h','w')])
    with get('bilateral','bilateral_encode',enc['sha']) as p:
        g=(h,*[t.tensor(p[k],device='cuda') for k in ('p','h','w')])
    return q,g,sha,prior


def select(x,idx):
    return tuple(z[idx] for z in x)


def pixels(m,files,idx):
    d=Images([files[i] for i in idx])
    return encode(m,t.stack([d[k] for k in range(len(idx))]).cuda())


def check_bank(j,m,q,g,n=8):
    _,photos,_,sketches,_=paths('sketchy_'+j)
    out={}
    for key,x,ds in [('sketch',q,sketches),('photo',g,photos)]:
        ids=np.linspace(0,len(ds)-1,n,dtype=int).tolist()
        alone=[pixels(m,ds,[i]) for i in ids]
        batch=pixels(m,ds,ids[::-1]+ids+ids[:3])
        mt=[]
        for ref,v,rows in zip(select(x,ids),batch,zip(*alone)):
            err=[ref-t.cat(rows),ref-v[:n].flip(0),ref-v[n:2*n],ref[:3]-v[2*n:]]
            mt.append(max(float(e.abs().max()) for e in err))
        assert max(mt)<2.e-4,mt
        out[key]=mt
    return dict(n=n,max_abs=out,order=['fp','patch','omit','mass'],tol=2.e-4)


def raw_affinity(p,r):
    return p@r.mT


def center2(a):
    b=a-a.mean(-1,keepdim=True)
    return b-b.mean(-2,keepdim=True)


def fp_order(j,f,h,prior):
    _,l,y,pi=labels(j)
    score=f@h.T
    tops=[]
    for r in score.split(512):
        a=r[:,pi].argsort(dim=1,descending=True,stable=True)[:,:1000]
        tops.append(a)
    ix=t.cat(tops)
    hits=l[ix]==y[:,None]
    cut=100*int(j)
    assert abs(float(hits[:,:cut].double().mean())*100-prior['metrics']['fp'][1])<1.e-7
    return score,pi[ix],hits,y
