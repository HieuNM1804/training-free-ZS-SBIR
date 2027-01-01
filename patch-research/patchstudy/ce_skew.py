"""Single-sketch signed contrast. Contrast on one gallery can be tested on the other."""
from ce_sphere import *

def score_sources(G,T,Q,F,photos,cut):
    ix=context(G,cut)
    W=t.zeros((len(G),len(G)),device=G.device).scatter_(1,ix,1./cut)
    M=W@post(G,T)
    del W
    M.square_()
    M.div_(M.sum(1,keepdim=True))
    for i in range(0,len(Q),128):
        sl=slice(i,i+128)
        yield sl,post(Q[sl],T)@M.T,F[sl]@photos.T

def read(G,T,Q,F,photos,cut,L,Y,j):
    vectors=[]; rows=[]
    for b,A,B in score_sources(G,T,Q,F,photos,cut):
        argA=A.topk(cut,1).indices
        argB=B.topk(cut,1).indices
        vectors.append(photos[argB].mean(1)-photos[argA].mean(1))
        # Only the evaluator sees L and Y.
        pair=[]
        for s in [A,B]:
            length=len(L) if j=='1' else cut
            ids=s.argsort(dim=1,descending=True,stable=True)[:,:length]
            hit=(L[ids]==Y[b,None]).float();cnt=hit.cumsum(1)
            pair.append((hit*cnt/t.arange(1,length+1,device=G.device)).sum(1)*100/cnt[:,-1].clamp_min(1))
        rows.append(t.stack(pair,1).cpu())
    return t.cat(vectors),t.cat(rows).numpy().astype(float)

def decide(V,models,ds):
    gen=[t.Generator(device='cuda').manual_seed(seed) for seed in [42,43,44]]
    D=t.stack(ds,2)
    columns=[]
    for i in range(0,len(V),96):
        x=V[i:i+96].cuda()
        f=x[:,0];p=x[:,1:]
        d=D[i:i+len(x)]
        a=(p*f[:,None]).sum(2)
        U=t.linalg.qr(t.stack([t.ones_like(a),a],2).double()).Q
        def test(r):
            z=r.double()@d.double()
            z=z-U@(U.mT@z)
            return (z**3).sum(1)>0
        idx=t.stack([m.choose(x,k)[0] for m,k in models],1)
        chosen=x[t.arange(len(x),device=x.device)[:,None],idx]
        cols=[test(p),(p.mean(1)[:,None]@d)[:,0]>0,(f[:,None]@d)[:,0]>0,
              (chosen*d.mT).sum(2)>0]
        for g in gen:
            noise=t.randn(len(x),47,47,dtype=t.float64,generator=g,device=x.device)
            _,O=mix(p,a,noise)
            r,O,steps=match_norms(p,a,O)
            cols.append(test(r))
        columns.append(t.stack(cols,2).cpu())
        if i%4800==0:print('decision',i,len(V),flush=True)
    return t.cat(columns).numpy()

def analyze(decisions,rows,y):
    # decisions are [query,source,rule]. Test A on B and B on A.
    flip=rows[:,[0,2,1],:]
    gain=flip[:,:,1]-flip[:,:,0]
    action=decisions*gain[:,:,None]
    out={}
    for name,part in [('full',slice(0,1)),('held',slice(1,3))]:
        v=action[:,part].mean(1)
        d=np.column_stack((v[:,:4],v[:,4:].mean(1)))
        info={'mean_gain':d.mean(0).tolist(),
              'rate':decisions[:,part,0].mean().item(),
              'base':float(flip[:,part,0].mean()),
              'net':ci(d[:,0],y),'vs_control':ci(d[:,0]-d[:,4],y),
              'positive':float(action[:,part,0].clip(min=0).mean()),
              'negative':float((-action[:,part,0]).clip(min=0).mean()),
              'bound':float(gain[:,part].clip(min=0).mean())}
        out[name]=info
    return out

@t.inference_mode()
def run(j):
    V,m,F,A,G,T,Q,B=load(j)
    L,Y=target(j)
    a,b=np.array_split(np.random.default_rng(42).permutation(len(G)),2)
    assert not np.intersect1d(a,b).size
    models=[];ds=[];rows=[]
    for v,k in [(np.arange(len(G)),200),(a,100),(b,100)]:
        print('gallery',j,len(v),flush=True)
        photos=m.G[v]
        d,r=read(G[v],T,Q,F,photos,k,L[v],Y,j)
        models.append((Index(photos),k));ds.append(d);rows.append(r)
    z=np.load(f'ce_apminimal{j}.npz');base=np.load(f'ce_apbase{j}.npz')
    y=Y.cpu().numpy();assert np.array_equal(z['y'],y) and np.array_equal(base['y'],y)
    assert np.allclose(z['qg'][:,0],rows[0][:,0],atol=.0001)
    assert np.allclose(base['fp'][:,0],rows[0][:,1],atol=.0001)
    decisions=decide(V,models,ds)
    out=analyze(decisions,np.stack(rows,axis=1),y)
    out['rules']=['skew','mean','fp','selected','rotated_mean']
    np.savez_compressed(f'ce_apskew{j}.npz',decisions=decisions,ap=np.stack(rows,axis=1),y=y)
    out['sha']=digest(f'ce_apskew{j}.npz')
    save('ce_skew',j,out)

if __name__=='__main__':
    init()
    for j in '12':run(j)
    print('DONE')
