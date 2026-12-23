from pathlib import Path
import os
from .role_b1inverse import source,pv,io,t,np,nt,normalize

@t.inference_mode()
def run(tag):
    io.setup();t.set_num_threads(2);r,c=nt.cached();D={}
    g=t.from_numpy(r['g']).cuda();y=g[r['s']];rank=t.arange(1,len(g)+1,device='cuda',dtype=t.double)
    s=r['s'];a,b=np.concatenate([h[np.array(np.triu_indices(len(h),1)).T] for v in np.unique(s) for h in [np.flatnonzero(s==v)]],axis=0).T
    i,j=t.from_numpy(np.stack([np.r_[a,b],np.r_[b,a]])).cuda()
    for k in ('B' if tag=='role_bexchangemass' else 'N'):
        if k=='B':
            m=pv.rebuild(*c['W']);Q=source(m,c['q'].cuda()).softmax(1);G=c['g'].cuda().double()@m.output_atoms.T
        else:
            Q,G=[t.cat([(100*(x.cuda()@T.T)).softmax(1) for x in c[u].split(512)]) for u,T in zip('qg',c[k].cuda())]
        top,second=Q.topk(2,1).indices.T
        rows=[];G=G.double();Q=Q.double()
        base=t.cat([x@G.T for x in Q.split(128)])
        def ap(x,l):
            hit=(g[x.argsort(dim=1,descending=True,stable=True)]==l[:,None]).double()
            return (hit*hit.cumsum(1)/rank).sum(1)/hit.sum(1)
        for st in range(0,len(i),128):
            u=i[st:st+128];v=j[st:st+128];x=base[u];q=top[u];out=[ap(x,y[u])]
            other=top[v];dist=(Q[u]-Q[u,other,None]).abs();m=t.arange(len(u),device='cuda')
            dist[m,q]=t.inf;dist[m,other]=t.inf;ctrl=t.where(q==other,q,dist.argmin(1))
            for w in (other,ctrl):
                z=x+(Q[u,q]-Q[u,w])[:,None]*(G.T[w]-G.T[q])
                if st==0:
                    tmp=Q[u].clone();ar=t.arange(len(u),device='cuda')
                    tmp[ar,q]=Q[u,w];tmp[ar,w]=Q[u,q]
                    assert t.allclose(tmp@G.T,z,atol=1e-10,rtol=1.e-8)
                out.append(ap(z,y[u]))
            out.extend([Q[u,q],Q[u,other],Q[u,ctrl]])
            rows.append(t.stack(out,1).cpu())
            if st%16384==0:print(k,st,flush=True)
        x=t.cat(rows).numpy();print(k,x.mean(0),flush=True);D[k]=x;D[k+'top']=top.cpu().numpy()
        del base,Q,G
    np.savez_compressed(io.OUT/(tag+'.npz'),a=a,b=b,code=io.sha(__file__),ref=io.sha(io.OUT/'native_support.npz'),dev=os.environ['CUDA_VISIBLE_DEVICES'],gpu=t.cuda.get_device_name(),ck=io.visual.CHECKPOINT_SHA,**D)
if __name__=='__main__':run(Path(__file__).stem)
