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
    U,V=c['W'].cuda();D,T=c['N'].cuda()
    z=lambda a,b:(100*(a@b.T)).softmax(1)
    C,F=z(q,U),z(R,V);P,H=z(q,D),z(R,T)
    h=t.load(io.META/'trace601_g.pt',weights_only=True,mmap=True)
    G=t.cat([normalize(v.ln_post(a[:,23].cuda().contiguous())@v.proj,dim=-1) for a in h.split(64)])
    E=z(G,V);J=z(G,T)
    res=[]
    for i,h in enumerate(X.split(64)):
        sl=slice(64*i,64*i+len(h));m=[];ranks=[]
        bs=[h@G.T,h@R.T];ws=[C[sl]@E.T,C[sl]@F.T];zs=[P[sl]@J.T,P[sl]@H.T]
        for sc in (bs+ws+zs if k=='B' else zs+ws+bs):
            v=sc.cpu()
            m.append(metric.evaluate.batched_metrics(v,y[sl],g,0,100))
            ix=((v+1.)*.5).clamp(min=t.finfo(v.dtype).eps,max=1.).topk(len(g),dim=1,sorted=True).indices
            ranks.append(ix.argsort(dim=1).cuda()+1)
        res.append(measure(ranks,(y[sl,None]==g).cuda(),m))
        if i%50==0:print(i,res[-1].shape,flush=True)
    res=np.concatenate(res)
    name='role_'+k.lower()+'timeanchor'
    np.savez_compressed(io.OUT/(name+'.npz'),a=res,code=io.sha(__file__),ref=io.sha(io.OUT/'native_support.npz'),dev=os.environ['CUDA_VISIBLE_DEVICES'],ev=io.sha(metric.evaluate.__file__),ck=r['ck'],gpu=t.cuda.get_device_name())

def measure(ranks,pos,m):
    ids=pos.nonzero();row,col=ids.T;M=pos.sum(1)
    a=[v.masked_fill(pos,pos.shape[1]+1).int() for v in ranks];tot=[]
    for i,j in (b.T for b in ids.split(1024)):
        code=t.zeros((len(i),pos.size(1)),device=i.device,dtype=t.int32)
        for bit,x in enumerate(a):code+=(x[i]<ranks[bit][i,j,None]).int()<<bit
        cnt=t.zeros((len(i),64),device=i.device,dtype=t.int32)
        tot.append(cnt.scatter_add_(1,code.long(),t.ones_like(code)))
    c=t.cat(tot).double();c[:,0]-=M[row];out=[]
    for b,r in enumerate(ranks[:2]):
        v=t.zeros((len(M),64),device=M.device,dtype=t.double).index_add_(0,row,c/r[row,col,None])/M[:,None]
        assert (abs(1-v[:,(t.arange(64)&(1<<b))>0].sum(1).cpu()-m[b][:,0])<1e-6).all()
        out.append(v.cpu())
    return t.cat(out+m,1).numpy()
if __name__=='__main__':run('B')
