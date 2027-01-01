"""Independent NumPy reconstruction for real photo lists, plus KD-SBIR replay."""
from cr_grade import read_rank
from cr_ballot import panels,wait_for,file_hash
from ce_diag import target
from selcore import *
from tf_sbir import metrics

def direct_check(ix,n,order):
    p=np.random.default_rng(42).permutation(n)
    k=ix.shape[-1]
    B=np.stack([np.bincount(a.ravel(),minlength=n) for a in ix])
    assert np.all(B.sum(1)==49*k) and B.max()<=49
    T=np.stack([np.bincount(a.ravel(),weights=np.tile(np.arange(k,0,-1),49),minlength=n) for a in ix])
    direct=B*(B-1)//2
    for h in range(4):
        diff=3*direct[h]-np.delete(direct,h,axis=0).sum(0)
        raw=p[np.lexsort((-T[h,p],-B[h,p]))]
        adjusted=p[np.lexsort((-T[h,p],-B[h,p],-diff[p]))]
        assert np.array_equal(raw,order[h+4])
        assert np.array_equal(adjusted,order[h])

def verify(j):
    meta=wait_for('cr_grade',j)
    rank=wait_for('cr_ballot',j)
    qg=wait_for('cr_qgrank',j)
    prop=wait_for('cr_propose',j)
    path=f'cr_local{j}.npz'
    assert file_hash(path)==meta['sha']
    z=np.load(path)
    L,Y=target(j)
    gl=L.cpu().numpy()
    y=Y.cpu().numpy()
    assert np.array_equal(y,z['y'])
    result={}
    for key,(ids,k) in panels(len(L)).items():
        votes=read_rank(f'cr_indices_{key}{j}.npy',prop[key]['sha'])
        order=read_rank(f'cr_order_{key}{j}.npy',rank[key]['sha'])
        base=read_rank(f'cr_qg_{key}{j}.npy',qg[key])
        observed=z[key]
        labels=gl[ids]
        checks=np.unique(np.linspace(0,len(order)-1,21).astype(int))
        assert order.shape[:2]==(len(y),9)
        for i in checks:
            direct_check(votes[i],len(ids),order[i])
        used=0
        replay=[]
        for i in range(0,len(y),96):
            sl=slice(i,i+96)
            for h in [0,4,8]:
                a=order[sl,h,:k]
                b=base[sl,0,:k]
                row=np.arange(len(a))[:,None]
                mask=np.zeros((len(a),len(ids)),dtype=bool)
                mask[row,b]=True
                fresh=(labels[a]==y[sl,None])&(~mask[row,a])
                got=fresh.sum(1)*(100/k)
                assert np.array_equal(got,observed[sl,h,3])
                used+=len(got)
            if key=='full':
                final=t.from_numpy(order[sl,0].astype(np.int64))
                assert t.equal(final.sort(1).values,t.arange(len(ids)).expand_as(final))
                p=t.empty(final.shape,dtype=t.float32)
                p.scatter_(1,final,t.linspace(.9,-.9,len(ids)).expand_as(p))
                rows=metrics.evaluate_batch(list(zip(p,Y[sl].cpu())),L.cpu(),
                                             0 if j=='1' else 200,100 if j=='1' else 200)
                replay.append(rows.numpy()*100)
        result[key]=dict(sampled_orders=len(checks)*8,new_hit_checks=used)
        if key=='full':
            replay=np.concatenate(replay).astype(float)
            diff=np.abs(replay-observed[:,0,:2])
            assert diff.max()<1e-3
            result[key].update(kd=replay.mean(0).tolist(),kd_n=len(replay),
                               kd_max_diff=diff.max(0).tolist())
        print('verified',j,key,flush=True)
    save('cr_verify',j,result)

if __name__=='__main__':
    init()
    for j in '12':verify(j)
    print('DONE')
