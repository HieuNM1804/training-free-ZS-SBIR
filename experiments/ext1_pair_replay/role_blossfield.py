"""Ext-1. Use labels only after retrieval. Each score is native to its baseline."""
from .role_ztrace import io,t,np,metric,nt,wb,states
from .role_b1inverse import pv
from pathlib import Path
import os

@t.inference_mode()
def run():
    tag=Path(__file__).stem;B=tag=='role_blossfield'
    reader=wb.setup();r,c=nt.cached();t.set_num_threads(2)
    X,Y=[c[k].cuda()[:,None,:] for k in ('q','g')]
    origin=io.OUT/('role_'+('b' if B else 'n')+'crosshub.npz')
    g=t.from_numpy(r['g']).long();y=g[r['s']];n=len(g);q=len(y)
    assert (n,q)==(17100,14179)
    if B:m=pv.rebuild(*c['W'])
    else:D,F=c['N'].cuda()
    out={}
    for key in ('B',) if B else ('N',):
        def encode(a,side):
            a=a.contiguous()
            if key=='V':return a
            if key=='B':return a if side else pv.query(m,a,601,30.)
            return (100*(a@(F if side else D).T)).softmax(1)
        Q,G=[encode(x[:,-1],j) if j else t.cat([encode(z,j) for z in x[:,-1].split(64)]) for j,x in enumerate((X,Y))]
        rows=[];baseline=[]
        for l in range(0,q,64):
            h=slice(l,l+64);k=(Q[h]@G.T).cpu()
            ap=metric.evaluate.batched_metrics(k,y[h],g,0,100)[:,0];baseline.append(ap)
            idx=((k+1)*.5).topk(n,1).indices
            same=g[idx]==y[h,None];rank=t.arange(1,n+1,dtype=t.double)
            loss=1-same.cumsum(1)/rank
            assert abs((loss*same).sum(1)/same.sum(1)+ap-1).max()<1e-5
            raw=t.empty_like(loss).scatter_(1,idx,loss)
            rows.extend([v[g==a].numpy() for v,a in zip(raw,y[h])])
        err=abs(t.cat(baseline).numpy()-r[key][:,0]);assert err.max()<1e-5
        rng=np.random.default_rng(42);stats=[];Qd=np.zeros((3,q));Gd=np.zeros((3,n));Y=y.numpy();A=g.numpy()
        def half(ids):
            a=rng.permutation(np.unique(ids));return np.isin(ids,a[:len(a)//2])
        for j in range(25):
            iq=np.where(Y==j)[0];ig=np.where(A==j)[0];mat=np.array([rows[u] for u in iq]);mu=mat.mean()
            a=mat.mean(1)-mu;b=mat.mean(0)-mu;e=mat-mu-a[:,None]-b[None,:]
            stats.append([mu,mat.var(),a.var(),b.var(),e.var()]);assert abs(sum(stats[-1][2:])-mat.var())<1e-10
            u=half(r['s'][iq]);v=half(ig)
            Qd[:,iq]=[a,mat[:,v].mean(1),mat[:,~v].mean(1)]
            Gd[:,ig]=[b,mat[u].mean(0),mat[~u].mean(0)]
        print(key,np.average(stats,0,weights=np.bincount(Y)),err.max(),flush=True)
        np.savez_compressed(io.OUT/(tag+'.npz'),stats=stats,Q=Qd,G=Gd,err=err.max(),mae=err.mean(),code=io.sha(__file__),base=io.sha(io.OUT/'native_support.npz'),ev=io.sha(metric.evaluate.__file__),dev=os.environ['CUDA_VISIBLE_DEVICES'])
if __name__=='__main__':run()
