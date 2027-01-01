"""Diagnostic with the same row angles, first and second moments and query axis."""
from ce_sphere import *

@t.inference_mode()
def run(j):
    V,m=loadce(j)
    L,Y=target(j)
    seeds=[42,43,44]
    gen=[t.Generator(device='cuda').manual_seed(seed) for seed in seeds]
    parts=[]; hard=[]; err=t.zeros(6,device='cuda');it=0;stats=[]
    for i in range(0,len(V),96):
        x=V[i:i+96].cuda()
        y=Y[i:i+len(x)]
        f=x[:,0];p=x[:,1:]
        a=(p*f[:,None]).sum(2)
        assert a.std(1).min()>1e-6
        near=a.argsort(dim=1,descending=True,stable=True)[:,:12]
        idx,u=m.choose(x)
        ref=m.X[(u@m.H.T).topk(400,1).indices].mean(1)
        fp_scores=f@m.G.T
        seed=((f-m.mu)@m.G.T).topk(200,1).indices
        hard.append(((L[seed]==y[:,None]).sum(1)<100).cpu())
        fap=metric(fp_scores,L,y,j)[:,0]
        out=[]
        for rep in range(4):
            if rep==0:pl=p
            else:
                z=t.randn(len(p),47,47,dtype=t.float64,generator=gen[rep-1],device='cuda')
                _,O=mix(p,a,z)
                pl,O,steps=match_norms(p,a,O)
                it=max(it,steps)
                stats.append((pl*p).sum(2).mean(1).cpu())
                # Check all orthogonal actions and sample 32 photo directions.
                U=p@m.G[:32].T; W=pl@m.G[:32].T
                err=t.maximum(err,t.stack([(O.mT@O-t.eye(49,device=O.device)).abs().amax().float(),
                    ((pl*f[:,None]).sum(2)-a).abs().amax(),
                    (W.mean(1)-U.mean(1)).abs().amax(),
                    (W.mT@W/49-U.mT@U/49).abs().amax(),
                    (pl.mean(1)-p.mean(1)).abs().amax(),
                    (pl.norm(dim=2)-p.norm(dim=2)).abs().amax()]))
            sel=choose(pl,near,m,ref)
            if rep==0: assert (sel[:,0]+1==idx).all()
            ap=grade(pl,m.G,L,y,j)
            best=ap.amax(1)
            out.append(t.stack([fap,t.maximum(best,fap),best,ap.gather(1,sel)[:,0],ap.mean(1),
                        (ap>fap[:,None]).float().mean(1)*100,pl.norm(dim=-1).amin(1)],1))
        parts.append(t.stack(out,1).cpu())
        if i%2400==0: print('progress',j,i,len(V),flush=True)
    assert err.max()<5e-6
    data=t.cat(parts).numpy().astype(float)
    h=t.cat(hard).numpy();y=Y.cpu().numpy()
    base=np.load(f'ce_apbase{j}.npz')
    assert np.array_equal(y,base['y']) and h.sum() in (3158,4407)
    for k,c in [('fp',0),('old',3)]:
        assert abs(base[k][:,0].mean()-data[:,0,c].mean())<0.005
    d=data[:,0]-data[:,1:].mean(1)
    out={'columns':['fp','best_or_fp','best','selected','mean','pct_better','min_norm'],
         'real_then_42_43_44':data.mean(0).tolist(),'max_errors':err.tolist(),
         'min_norm':float(data[:,:,-1].min()),'hard_n':int(h.sum())}
    for name,k in [('h1',1),('h2',3),('best',2),('mean',4)]:
        out[name]=ci(d[:,k],y)
        out[name+'_hard']=[float(data[h,0,k].mean()),float(data[h,1:,k].mean()),float(d[h,k].mean())]
    np.savez_compressed(f'ce_constrained_local{j}.npz',y=y,h=h,data=data)
    out['max_iterations']=it
    out['mean_alignment_q10_50_90']=np.quantile(t.cat(stats).numpy(),[.10,.5,.90]).tolist()
    out['h1_hard_ci']=ci(d[h,1],y[h])
    out['h2_hard_ci']=ci(d[h,3],y[h])
    out['sha']=digest(f'ce_constrained_local{j}.npz')
    save('ce_constrained',j,out)

if __name__=='__main__':
    init()
    for j in '12':run(j)
    print('DONE')
