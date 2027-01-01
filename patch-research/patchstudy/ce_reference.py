"""Label-dependent support substitution, for diagnostics only. No inference use."""
from ce_transfer import grade_tokens, candidate_set, checked
from ce_rivals import index, dominant
from ce_read import *

def miss_mask(Q,T,G,ids,labels,Y):
    M=index(G[ids],T,100)
    mask=[]
    for i in range(0,len(Y),128):
        sl=slice(i,i+128)
        q=post(Q[sl],T)
        w=dominant(q,M,100)
        alt=q.scatter(1,w[:,None],0.)
        def top(p):
            return (p@M.T).argsort(dim=1,descending=True,stable=True)[:,:100]
        mask.append((labels[t.cat([top(q),top(alt)],1)]!=Y[sl,None]).all(1).cpu())
    return t.cat(mask).numpy()

def choose_score(x,ref,src):
    p=x[:,1:]
    scale=((p@src.cov)*p).sum(2).clamp_min(1e-12).sqrt()
    score=(p*src.X[ref].mean(1)[:,None]).sum(2)/scale
    near=(p*x[:,0:1]).sum(2).argsort(dim=1,descending=True,stable=True)[:,:12]
    return near.gather(1,score.gather(1,near).argmax(1,True))[:,0]+1

def batch(x,src,dest,L,D,Y,j,m):
    row=t.arange(len(x),device='cuda')
    old,u=src.choose(x,100)
    sim=u@src.H.T
    group=sim.topk(200,1).indices
    raw=choose_score(x,group,src)
    assert t.equal(raw,old)
    # Only this retrospective audit can see the true class or label others.
    counts=t.zeros(len(x),int(L.max())+1,device='cuda')
    counts.scatter_add_(1,L[group].long(),t.ones_like(group,dtype=t.float32))
    wrong=counts.scatter(1,Y[:,None].long(),-1).argmax(1)
    assert (wrong!=Y).all()
    picked=[old,choose_score(x,group[:,:m],src)]
    for cls in (Y,wrong):
        support=sim.masked_fill(L[None,:]!=cls[:,None],-t.inf).topk(m,1).indices
        assert (L[support]==cls[:,None]).all()
        picked.append(choose_score(x,support,src))
    # Compute the 12 APs in original position order. No fallback to FP.
    keep=candidate_set(x)
    keep[:,0]=False
    cols=keep.nonzero(as_tuple=True)[1].view(len(x),12)
    tokens=x[row[:,None],cols]
    a=grade_tokens(tokens,src,L,Y,j)
    b=grade_tokens(tokens,dest,D,Y,j)
    winner=a.argmax(1)
    positions=t.stack(picked,1)
    eq=positions[:,:,None]==cols[:,None,:]
    assert (eq.sum(2)==1).all()
    picks=eq.long().argmax(2)
    truth=(L[group[:,:m]]==Y[:,None]).float().mean(1)
    return t.cat([b.gather(1,picks),b[row,winner,None],truth[:,None]*100],1).cpu()

def summarize(z,y,mask):
    _,cls=np.unique(y[mask],return_inverse=True)
    a=z[mask]
    old,raw,pos,neg,best,pure=a.T
    def bootstrap(d):return np.round(ci(d,cls),5).tolist()
    return dict(n=len(a),averages=a.mean(0).round(5).tolist(),
          vs_start=bootstrap(pos-raw),vs_wrong=bootstrap(pos-neg),
          delta_ceiling=bootstrap(best-raw),above_half=bootstrap((pos-raw)-.5*(best-raw)),
          fraction=float((pos-raw).mean()/(best-raw).mean()))

@t.inference_mode()
def run(j):
    V,models,F,A,G,T,Q,B=load(j)
    L,Y=target(j)
    y=Y.cpu().numpy()
    a,b=np.array_split(np.random.default_rng(42).permutation(len(L)),2)
    path=f'ce_transfer_local{j}.npz'
    checked(path,json.loads(Path(f'ce_transfer_{j}.json').read_text())['sha'])
    ref=np.load(path)['x'][:,0,:]
    source=json.loads(Path(f'ce_source_{j}.json').read_text())
    out=dict(columns=['old200','old_m','true_m','wrong_m','source_best_12','old_m_purity_pct'])
    for s,(name,ids,other) in enumerate([('ab',a,b),('ba',b,a)]):
        labels=L[ids]
        m=min(200,int(t.bincount(labels.long()).min()))
        assert m>0 and not np.intersect1d(ids,other).size
        mask=miss_mask(Q,T,G,ids,labels,Y)
        assert mask.sum()==source[name]['source']['n']
        src=Index(models.G[ids])
        dest=Index(models.G[other])
        z=t.cat([batch(V[i:i+96].cuda(),src,dest,labels,L[other],Y[i:i+96],j,m)
                 for i in range(0,len(V),96)]).numpy().astype(float)
        assert np.isfinite(z).all()
        err=np.abs(z[:,0]-ref[:,s,1])
        assert err.mean()<.01 and abs(z[mask,0].mean()-source[name]['source']['ap'][1])<.03
        out[name]=dict(m=m,source=summarize(z,y,mask),all=summarize(z,y,np.ones(len(y),dtype=bool)),
                       old_ap_error=[float(err.mean()),float(err.max())])
        print('substitution',j,name,m,flush=True)
    save('ce_reference',j,out)
if __name__=='__main__':
    init()
    for j in '12':run(j)
    print('DONE')
