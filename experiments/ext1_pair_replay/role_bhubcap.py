"""Ext-1. Use labels only after retrieval. Each score is native to its baseline."""
from .role_ztrace import io,t,np,metric,nt,wb,states
from .role_b1inverse import pv
from pathlib import Path
import os

@t.inference_mode()
def run():
    tag=Path(__file__).stem;B=tag=='role_bhubcap'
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
        win=t.from_numpy(np.load(origin)[key+'_ids'][:,2]);I=g[win]!=y
        wrong=t.zeros(25,n,dtype=t.bool);wrong[y[I],win[I]]=True
        votes=wrong.sum(0)[None,:]-wrong.long();neg=g!=t.arange(25)[:,None]
        group=(votes>=1)&neg;rand=t.zeros_like(group);rng=np.random.default_rng(42)
        for j in range(25):rand[j,rng.choice(np.where(neg[j])[0],int(group[j].sum()),replace=False)]=True
        marks=t.stack((group,(votes>=2)&neg,rand));Z=[];M=[]
        for l in range(0,q,64):
            h=slice(l,l+64);k=(Q[h]@G.T).cpu()
            ap=metric.evaluate.batched_metrics(k,y[h],g,0,100)[:,0]
            idx=((k+1)*.5).topk(n,1).indices
            assert t.equal(win[h],idx[:,0]);yes=g[idx]==y[h,None]
            base=t.arange(1,n+1,dtype=t.double)[None,:].expand_as(idx)
            numer=yes.cumsum(1).double();den=yes.sum(1)
            def get(ranks):return ((numer/ranks.clamp(min=1))*yes).sum(1)/den
            z=[get(base)];assert abs(z[0]-ap).max()<1e-5
            for mask in marks:
                drop=mask[y[h]].gather(1,idx);assert not (drop&yes).any()
                z.append(get(base-drop.cumsum(1)))
            Z.append(t.stack(z,1));M.append(ap)
        x=t.cat(Z);err=abs(t.cat(M).numpy()-r[key][:,0]);assert err.max()<1e-5
        ss=t.zeros(25,4,dtype=t.double).index_add_(0,y,x)
        print(key,ss.sum(0)/q,err.max())
        np.savez_compressed(io.OUT/(tag+'.npz'),sums=ss.numpy(),err=err.max(),mae=err.mean(),prev=io.sha(origin),code=io.sha(__file__),base=io.sha(io.OUT/'native_support.npz'),ev=io.sha(metric.evaluate.__file__),dev=os.environ['CUDA_VISIBLE_DEVICES'])
if __name__=='__main__':run()
