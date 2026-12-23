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
    L=100*(R@T.T);logZ=t.logsumexp(L,1)
    den=t.stack([logZ-L.mean(1),logZ-L.median(1).values]).double()
    res=[]
    for i,h in enumerate(X.split(64)):
        sl=slice(64*i,64*i+len(h));m=[];ranks=[]
        for v in ((h@R.T).cpu(),(P[sl]@H.T).cpu()):
            m.append(metric.evaluate.batched_metrics(v,y[sl],g,0,100))
            ix=((v+1.)*.5).clamp(min=t.finfo(v.dtype).eps,max=1.).topk(len(g),dim=1,sorted=True).indices
            ranks.append(ix.argsort(dim=1).cuda()+1)
        res.append(measure(*ranks,den,(y[sl,None]==g).cuda(),v.cuda(),m))
        if i%50==0:print(i,res[-1].shape,flush=True)
    res=np.concatenate(res)
    name='role_'+k.lower()+'newden'
    np.savez_compressed(io.OUT/(name+'.npz'),a=res,code=io.sha(__file__),ref=io.sha(io.OUT/'native_support.npz'),dev=os.environ['CUDA_VISIBLE_DEVICES'],ev=io.sha(metric.evaluate.__file__),ck=r['ck'],gpu=t.cuda.get_device_name())

def measure(a,b,den,pos,v,m):
    M=pos.sum(1);idx=pos.nonzero();row,col=idx.T
    scores=v.double().log()[None]+den[:,None,:]
    assert t.isfinite(scores).all()
    # Only use the order of the counterfactual log scores. Exclude exact ties.
    aa=a.masked_fill(pos,pos.shape[1]+1).int();bb=b.masked_fill(pos,pos.shape[1]+1).int()
    keep=[]
    for ids in idx.split(1024):
        i,j=ids.T
        old=aa[i]<a[i,j,None].int();now=bb[i]<b[i,j,None].int()
        fixed=old&~now;new=now&~old&~pos[i]
        out=[fixed.sum(1),new.sum(1)]
        for z in scores:
            out.extend([(fixed&(z[i]>z[i,j,None])).sum(1),(new&(z[i]<z[i,j,None])).sum(1)])
        keep.append(t.stack(out,1))
    V=t.cat(keep);rank=t.stack([a[row,col],b[row,col]],1).repeat(1,3)
    vals=t.zeros(len(a),6,device=a.device,dtype=t.float64).index_add_(0,row,V.double()/rank)/M[:,None]
    return t.cat([vals.cpu(),*m],1).numpy()
if __name__=='__main__':run('B')
