from .role_b1trace import io,nt,t,np,wb,normalize
from .role_b1inverse import metric
from pathlib import Path
import os

@t.inference_mode()
def run(k):
    v=wb.setup().visual;r,c=nt.cached();t.set_num_threads(2)
    g=t.from_numpy(r['g']);src=t.from_numpy(r['s']).long();y=g[src];drawn=t.zeros_like(g,dtype=t.bool);drawn[src]=True;q=c['q'].cuda()
    from .role_b1inverse import pv
    X=pv.query(pv.rebuild(*c['W']),q,601,30.);R=c['g'].cuda()
    D,T=c['W' if k=='B' else 'N'].cuda()
    P=(100*(q@D.T)).softmax(1);H=(100*(R@T.T)).softmax(1)
    res=[]
    for i,h in enumerate(X.split(64)):
        sl=slice(64*i,64*i+len(h));m=[];ranks=[]
        for v in ((h@R.T).cpu(),(P[sl]@H.T).cpu()):
            m.append(metric.evaluate.batched_metrics(v,y[sl],g,0,100))
            ix=((v+1.)*.5).clamp(min=t.finfo(v.dtype).eps,max=1.).topk(len(g),dim=1,sorted=True).indices
            ranks.append(ix.argsort(dim=1).cuda()+1)
        res.append(measure(*ranks,src[sl].cuda(),(y[sl,None]==g).cuda(),drawn.cuda(),m))
        if i%50==0:print(i,res[-1].shape,flush=True)
    res=np.concatenate(res)
    name='role_'+k.lower()+'renew'
    np.savez_compressed(io.OUT/(name+'.npz'),a=res,code=io.sha(__file__),ref=io.sha(io.OUT/'native_support.npz'),dev=os.environ['CUDA_VISIBLE_DEVICES'],ev=io.sha(metric.evaluate.__file__),ck=r['ck'],gpu=t.cuda.get_device_name())

def measure(a,b,src,pos,drawn,m):
    M=pos.sum(1);N=len(drawn)-M;idx=pos.nonzero();row,col=idx.T
    def neg(x):
        return (x-(pos.gather(1,x.argsort(1))).cumsum(1).gather(1,x-1))[row,col]
    ka,kb=neg(a),neg(b)
    # Count common inversions in bounded chunks. Ranks are permutations.
    aa=a.masked_fill(pos,len(drawn)+1).int();bb=b.masked_fill(pos,len(drawn)+1).int()
    keep=[]
    for ids in idx.split(2048):
        i,j=ids.T
        keep.append(((aa[i]<a[i,j,None].int())&(bb[i]<b[i,j,None].int())).sum(1))
    kept=t.cat(keep);fixed=ka-kept;new=kb-kept
    assert (kept>=0).all() and (fixed>=0).all() and (new>=0).all()
    def counts(x):return t.zeros_like(M).scatter_add_(0,row,x)
    def avg(x):
        p=counts(x*(src[row]==col));u=counts(x*drawn[col])-p
        return [p.double(),u.double()/99]
    def total(x):return t.zeros(len(a),device=a.device,dtype=t.float64).scatter_add_(0,row,x)/M
    r0=a[row,col].double();r1=b[row,col].double()
    v=t.stack([N,*avg(ka),*avg(kb),*avg(fixed),*avg(new),total(fixed/r0),total(new/r1),total(kept/r0),total(kept/r1)],1).cpu()
    assert (abs(1-v[:,9]-v[:,11]-m[0][:,0])<1e-6).all() and (abs(1-v[:,10]-v[:,12]-m[1][:,0])<1e-6).all()
    return t.cat([v,*m],1).numpy()

if __name__=='__main__':run('B')
