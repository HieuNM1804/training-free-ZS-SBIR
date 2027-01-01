from ce_diag import *
from tf_sbir import metrics

def load(j,txt=True):
    V,m=loadce(j);n=np.load(f'native_ce{j}.npz');assert digest(f'native_ce{j}.npz') in Path('ce_native.log').read_text()
    f=V[:,0].cuda();a=t.tensor(n['q'],device='cuda');g=t.tensor(n['g'],device='cuda');assert str(n['rgb']) in Path('ce_cache.log').read_text()
    if not txt:return V,m,f,a,g
    for _ in range(120):
        s=Path('ce_language.log').read_text()
        if 'Traceback' in s:raise ValueError(s[-400:])
        if f' {j} {len(f)} ' in s:break
        time.sleep(5)
    assert digest('t_ce.npy') in s and digest(f'p376_ce{j}.npz') in s
    T=t.tensor(np.load('t_ce.npy'),device='cuda');z=np.load(f'p376_ce{j}.npz');assert str(n['rgb'])==str(z['rgb'])
    q=t.tensor(z['q'],device='cuda');b=t.tensor(z['g'],device='cuda')
    return V,m,f,a,g,T,q,b

def post(x,T,temp=90):return (temp*(x@T.T)).softmax(-1)
def center(x):return normalize(x-x.mean(0),dim=1)
def metric(s,L,Y,j):
    cut=len(L) if j=='1' else 200;pk=100 if j=='1' else 200
    ids=s.argsort(dim=-1,descending=True,stable=True)[:,:cut];hit=L[ids].eq(Y[:,None]).float();cnt=hit.cumsum(1)
    ap=(hit*cnt/t.arange(1,cut+1,device=s.device)).sum(1)*100/cnt[:,-1].clamp_min(1)
    return t.stack([ap,cnt[:,pk-1]*(100/pk),cnt[:,199]*.5],1)

def evaluate(j,rows,extra=''):
    L,Y=target(j);out={};ids=[]
    for name,col in rows.items():
        val=t.cat(col).cpu().numpy().astype(float);out[name]=val
    np.savez_compressed(f'ce_ap{extra}{j}.npz',**out,y=Y.cpu().numpy());return out

def results(d,hard):
    return {k:[*np.mean(v,axis=0).tolist(),float(v[hard,0].mean()),float(v[~hard,0].mean())] for k,v in d.items()}
