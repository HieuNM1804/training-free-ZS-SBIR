"""Ext-1. Use labels only after retrieval. Each score is native to its baseline."""
from .role_ztrace import io,t,np,metric,nt,wb,states
from .role_b1inverse import pv
from pathlib import Path
import os

@t.inference_mode()
def run():
    tag=Path(__file__).stem;B=tag=='role_bcrosshub'
    reader=wb.setup();r,c=nt.cached();t.set_num_threads(2)
    X,hx=states(reader.visual,c,0);Y,hy=states(reader.visual,c,1)
    g=t.from_numpy(r['g']).long();y=g[r['s']];n=len(g);q=len(y)
    assert (n,q)==(17100,14179)
    if B:m=pv.rebuild(*c['W'])
    else:D,F=c['N'].cuda()
    out={}
    for key in ('B','V') if B else ('N',):
        def encode(a,side):
            a=a.contiguous()
            if key=='V':return a
            if key=='B':return a if side else pv.query(m,a,601,30.)
            return (100*(a@(F if side else D).T)).softmax(1)
        Q,G=[encode(x[:,-1],j) if j else t.cat([encode(z,j) for z in x[:,-1].split(64)]) for j,x in enumerate((X,Y))]
        dates=[];cst=t.zeros(25,n,dtype=t.double);aps=[];ties=[]
        rank=t.arange(1,n+1,dtype=t.double)
        for l in range(0,q,64):
            h=slice(l,l+64);k=(Q[h]@G.T).cpu()
            ap=metric.evaluate.batched_metrics(k,y[h],g,0,100)[:,0];aps.append(ap)
            val,idx=((k+1)*.5).topk(n,1);ties.append(val[:,0]==val[:,1])
            same=g[idx]==y[h,None];mask=same.double()/(rank*same.sum(1,True))
            charge=mask.flip(1).cumsum(1).flip(1)*(~same)
            assert abs(charge.sum(1)+ap-1).max()<1e-5
            cst.index_add_(0,y[h],t.empty_like(charge).scatter_(1,idx,charge))
            def first(z):return idx.gather(1,z.int().argmax(1,keepdim=True)).flatten()
            dates.append(t.stack((first(same),first(~same),idx[:,0]),1))
        ap=t.cat(aps).numpy();ids=t.cat(dates);hit=ids[:,2]==ids[:,0]
        print(key,ap.mean(),int(hit.sum()),int(t.cat(ties).sum()),flush=True)
        err=abs(ap-r[key][:,0]);print('max mae',err.max(),err.mean(),flush=True);assert err.max()<1.e-5
        wrong=t.zeros(25,n,dtype=t.long);a=y[~hit];b=ids[~hit,2]
        wrong.index_put_((a,b),t.ones_like(a),accumulate=True)
        other=(wrong>0).sum(0)[None,:]>(wrong>0).long()
        stats=t.stack([cst.sum(1),(other*cst).sum(1),(other&(g!=t.arange(25)[:,None])).sum(1),t.bincount(y,minlength=25)],1)
        rng=np.random.default_rng(42);rand=np.empty((q,2),np.int64)
        for j in range(25):
            I=np.where(y.numpy()==j)[0]
            for col,mask in enumerate((g==j,g!=j)):
                rand[I,col]=rng.choice(np.where(mask.numpy())[0],len(I))
        pairs=t.cat((ids[:,:2],t.from_numpy(rand)),1).cuda()
        win=t.zeros((25,2,25,2),dtype=t.double)
        def count(v):return (v[:,:,0]>v[:,:,1]).double()+.5*(v[:,:,0]==v[:,:,1]).double()
        for k in range(25):
            for side in (0,1):
                A,H=(Q,G) if k==24 else ((Q,t.cat([encode(z,1) for z in Y[:,k].split(64)])) if side else (t.cat([encode(z,0) for z in X[:,k].split(64)]),G))
                for l in range(0,q,64):
                    h=slice(l,l+64)
                    v=(A[h,None,:]*H[pairs[h]]).sum(-1).reshape(-1,2,2)
                    win[k,side].index_add_(0,y[h],count(v).cpu())
                del A,H
            if k%6==0:print(key,k,win[k].sum(1)/q,flush=True)
        out.update({key+'_'+s:v.numpy() for s,v in [('win',win),('stats',stats),('ids',ids),('ties',t.cat(ties)),('cost',cst)]})
        del Q,G
    np.savez_compressed(io.OUT/(tag+'.npz'),**out,x=hx,y=hy,code=io.sha(__file__),ev=io.sha(metric.evaluate.__file__),base=io.sha(io.OUT/'native_support.npz'),dev=os.environ['CUDA_VISIBLE_DEVICES'],gpu=t.cuda.get_device_name())
if __name__=='__main__':run()
