"""Sensitivity of transfer diagnostics. Selection by source AP is for analysis only."""
from ce_transfer import grade_tokens, candidate_set, transfer, checked
from ce_rivals import index, dominant
from ce_read import *

def profile(a,y,mask):
    _,grp=np.unique(y[mask],return_inverse=True)
    d=a[mask]
    summary=lambda x: [round(float(v),5) for v in ci(x,grp)]
    return dict(n=len(d),classes=int(grp.max()+1),ap=d.mean(0).round(5).tolist(),
                extra_12=summary(d[:,3]-d[:,2]),extra_49=summary(d[:,4]-d[:,3]),
                extra_real=summary(d[:,4]-d[:,5]),retain_fp=summary(d[:,2]-d[:,1]))

def independent(x,g,labels,y,j):
    # Reference API is a simple per-token CPU sort. Work from the same cosines.
    scores=(x@g.T).cpu().numpy()
    truth=labels.cpu().numpy()
    result=[]
    for row in scores:
        ranks=np.argsort(-row,kind='stable')
        if j=='2':ranks=ranks[:100]
        hit=np.flatnonzero(truth[ranks]==int(y))+1
        result.append(100*(np.arange(1,len(hit)+1)/hit).sum()/max(1,len(hit)))
    return np.asarray(result)

@t.inference_mode()
def run(j):
    x,m,F,A,G,T,Q,B=load(j)
    L,Y=target(j)
    y=Y.cpu().numpy()
    path=f'ce_transfer_local{j}.npz'
    checked(path,json.loads(Path(f'ce_transfer_{j}.json').read_text())['sha'])
    z=np.load(path)
    assert np.array_equal(y,z['y'])
    vals=z['x']
    a,b=np.array_split(np.random.default_rng(42).permutation(len(L)),2)
    assert not np.intersect1d(a,b).size
    out=dict(columns=['fp','old','source_old_or_fp','source12','source49','mixed_source49'])
    for s,(name,rev,ids,other) in enumerate([('ab','ba',a,b),('ba','ab',b,a)]):
        # Own-half w equals the word passed to the OTHER half in the main run.
        M=index(G[ids],T,100)
        own=np.load(f'ce_ordered_{rev}{j}.npy',mmap_mode='r')
        mates=np.load(f'ce_paired_{name}{j}.npz')
        assert np.array_equal(np.load(f'ce_paired_{rev}{j}.npz')['ids'],ids)
        assert np.array_equal(mates['ids'],other)
        source_y=L[ids]
        dest_y=L[other]
        parts=[]
        for i in range(0,len(Q),128):
            sl=slice(i,i+128)
            q=post(Q[sl],T)
            w=dominant(q,M,100)
            assert np.array_equal(w.cpu().numpy(),mates['w'][sl])
            top=(q@M.T).argsort(dim=1,descending=True,stable=True)[:,:100]
            assert np.array_equal(top.cpu().numpy(),own[sl,:100])
            alt=(q.scatter(1,w[:,None],0.)@M.T).argsort(dim=1,descending=True,stable=True)[:,:100]
            parts.append((source_y[t.cat([top,alt],1)]!=Y[sl,None]).all(1).cpu())
        mask=t.cat(parts).numpy()
        del M
        src,dest=Index(m.G[ids]),Index(m.G[other])
        arr=vals[:,0,s]
        base=[]
        error=[]
        for k in range(0,len(x),96):
            v=x[k:k+96].cuda()
            yb=Y[k:k+len(v)]
            keep=candidate_set(v)
            pos=src.choose(v,100)[0]
            u=grade_tokens(v,src,source_y,yb,j)
            r=grade_tokens(v,dest,dest_y,yb,j)
            old=transfer(u,r,keep,pos).cpu().numpy()
            assert np.array_equal(old,arr[k:k+len(v)])
            if k%1920==0:
                # Check AP independently for 50 rankings in both halves.
                for idx,lab,observed in [(src,source_y,u),(dest,dest_y,r)]:
                    hit=independent(v[0],idx.G,lab,yb[0],j)
                    error.append(float(np.abs(hit-observed[0].cpu().numpy()).max()))
            # Both enjoy the right to fall back to FP. Limit the first to a single old patch.
            use=u.gather(1,pos[:,None])[:,0]>u[:,0]
            base.append(t.where(use,r.gather(1,pos[:,None])[:,0],r[:,0]).cpu())
        assert max(error)<0.05,max(error)
        choice=t.cat(base).numpy()
        data=np.stack([arr[:,0],arr[:,1],choice,arr[:,2],arr[:,3],vals[:,1:,s,3].mean(1)],1)
        out[name]=dict(source=profile(data,y,mask),both=profile(data,y,z['absent']),
                       all=profile(data,y,np.ones(len(y),dtype=bool)),
                       max_cpu_error=max(error),ap_checks=50*len(error))
        print('checked',j,name,flush=True)
    save('ce_source',j,out)

if __name__=='__main__':
    init()
    for j in '12':
        for _ in range(180):
            log=Path('ce_transfer.log').read_text()
            if 'Traceback' in log:raise RuntimeError(log[-450:])
            if f'ce_transfer_{j}.json' in log:break
            time.sleep(5)
        else:raise TimeoutError('Waiting for transfer audit')
        assert digest(f'ce_transfer_{j}.json') in log
        run(j)
    print('DONE')
