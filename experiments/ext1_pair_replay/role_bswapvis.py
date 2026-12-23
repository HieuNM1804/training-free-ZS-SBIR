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
    qv,gv=io.features('zero')
    gen=t.Generator(device='cuda').manual_seed(42)
    vis=t.cat([((z@gv.T).cpu()+1).mul(.5).clamp(min=1.1920928955078125e-7,max=1.).topk(len(g),dim=1).indices.argsort(1).int() for z in qv.split(64)]).cuda()
    res=[]
    for i,h in enumerate(X.split(64)):
        sl=slice(64*i,64*i+len(h));m=[];ranks=[]
        bs=[h@G.T,h@R.T];ws=[C[sl]@E.T,C[sl]@F.T];zs=[P[sl]@J.T,P[sl]@H.T]
        for sc in (bs+ws+zs if k=='B' else zs+ws+bs):
            v=sc.cpu()
            m.append(metric.evaluate.batched_metrics(v,y[sl],g,0,100))
            ix=((v+1.)*.5).clamp(min=t.finfo(v.dtype).eps,max=1.).topk(len(g),dim=1,sorted=True).indices
            ranks.append(ix.argsort(dim=1).cuda()+1)
        sv=(qv[sl]@gv.T).cpu()
        m.append(metric.evaluate.batched_metrics(sv,y[sl],g,0,100))
        index=((sv+1.)*.5).clamp(min=t.finfo(sv.dtype).eps,max=1.).topk(len(g),dim=1,sorted=True).indices
        ranks.append(index.argsort(dim=1).cuda()+1)
        assert t.equal(vis[sl].long()+1,ranks[6]);tgt=(y[sl,None]==g).cuda()
        order=ranks[1].argsort(1);hits=tgt.gather(1,order);neg=(~hits).cumsum(1)
        w=hits.double()*neg/t.arange(1,len(g)+1,device='cuda');loss=w.sum(1)/hits.sum(1)
        w[loss==0,0]=1
        j=t.multinomial(w,2048,replacement=True,generator=gen)
        u=t.rand(j.shape,device='cuda',generator=gen,dtype=t.double)
        n=t.searchsorted(neg,(u*neg.gather(1,j)).long(),right=True)
        a=order.gather(1,j);b=order.gather(1,n)
        same=t.stack([z.gather(1,a)>z.gather(1,b) for z in ranks[:6]]).all(0)
        def aggregate(x):return (x.double().reshape(len(h),2,-1).mean(2)*loss[:,None]).cpu()
        cur=ranks[6].gather(1,a)>ranks[6].gather(1,b)
        extra=other(vis,src,y,sl,a,b)
        vals=[same,cur,same*cur,*extra,same*extra[0],same*extra[1]]
        res.append(t.cat([t.stack([aggregate(v) for v in vals],2).flatten(1),*m],1).numpy())
        if i%50==0:print(i,res[-1].shape,flush=True)
    res=np.concatenate(res)
    name='role_'+k.lower()+'swapvis'
    np.savez_compressed(io.OUT/(name+'.npz'),a=res,code=io.sha(__file__),ref=io.sha(io.OUT/'native_support.npz'),dev=os.environ['CUDA_VISIBLE_DEVICES'],ev=io.sha(metric.evaluate.__file__),ck=r['ck'],gpu=t.cuda.get_device_name())


def other(vis,src,y,sl,a,b):
    # All rankings were obtained independently. This comparison uses labels only after ranking.
    peer=t.zeros_like(a,dtype=t.float32);cls=t.zeros_like(peer)
    for label in y[sl].unique():
        ix=(y[sl]==label).nonzero().flatten();ix0=ix+sl.start
        others=(y==label).nonzero().flatten();rows=others.cuda()[None,:,None]
        same=(src[others][None]==src[ix0,None]);between=(~same).cuda()
        within=(same & (others[None]!=ix0[:,None])).cuda()
        for start in range(0,a.size(1),256):
            z=slice(start,start+256);hit=(vis[rows,a[ix,None,z]]>vis[rows,b[ix,None,z]])
            for target,mask in [(peer,within),(cls,between)]:
                target[ix,z]=(hit & mask[:,:,None]).sum(1).float()/mask.sum(1,keepdim=True).clamp_min(1)
    return peer,cls
if __name__=='__main__':run('B')
