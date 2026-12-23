from pathlib import Path
import os
from .role_b1inverse import source,pv,io,t,np,nt,normalize

def others(x):
    a=x.double();zero=t.zeros_like(a[:1]);f=t.cat([zero,a[:-1].cumsum(0)])
    return f+t.cat([a[1:].flip(0).cumsum(0).flip(0),zero])

@t.inference_mode()
def run(tag):
    io.setup();t.set_num_threads(2);r,c=nt.cached();D={}
    g=t.from_numpy(r['g']).cuda();y=g[r['s']];rank=t.arange(1,len(g)+1,device='cuda',dtype=t.double)
    def ap(s,h):
        order=s.argsort(dim=1,descending=True,stable=True)
        a=(g[order]==y[h,None]).double()
        return (a.cumsum(1)/rank*a).sum(1)/a.sum(1)
    for k in ('BW' if tag=='role_bonepanel' else 'N'):
        if k=='B':
            m=pv.rebuild(*c['W']);Q=source(m,c['q'].cuda()).softmax(1);G=c['g'].cuda().double()
        else:
            Q,G=[t.cat([(100*(x.cuda()@T.T)).softmax(1) for x in c[a].split(512)]) for a,T in zip('qg',c[k].cuda())]
        for seed in [43,44]:
            ids=np.random.default_rng(seed).permutation(Q.size(1))%16
            groups=[t.from_numpy(np.where(ids==i)[0]).cuda() for i in range(16)]
            if k!='B':
                parts=[G[:,j].contiguous() for j in groups];mass=others(t.stack([v.double().sum(1) for v in parts]));assert mass.min()>0
            rows=[]
            for i in range(0,len(Q),128):
                h=slice(i,i+128);q=Q[h]
                if k=='B':
                    block=t.stack([q[:,j]@m.output_atoms[j] for j in groups]);sc=normalize(others(block),dim=2)@G.T
                    full=normalize(block.sum(0),dim=1)@G.T
                else:
                    block=t.stack([q[:,j]@v.T for j,v in zip(groups,parts)]);sc=others(block);full=block.double().sum(0)
                out=[ap(full,h),*[ap(u,h) for u in sc]]
                if k!='B':out.extend(ap(u/v,h) for u,v in zip(sc,mass))
                rows.append(t.stack(out,1).cpu());del block,sc,full
                if i%4096==0:print(k,seed,i,flush=True)
            x=t.cat(rows).numpy();print(k,seed,x[:,0].mean(),abs(x[:,0]-r[k][:,0]).mean(),flush=True)
            D[k+str(seed)]=x
    np.savez_compressed(io.OUT/(tag+'.npz'),code=io.sha(__file__),ref=io.sha(io.OUT/'native_support.npz'),dev=os.environ['CUDA_VISIBLE_DEVICES'],gpu=t.cuda.get_device_name(),ck=io.visual.CHECKPOINT_SHA,**D)
if __name__=='__main__':run(Path(__file__).stem)
