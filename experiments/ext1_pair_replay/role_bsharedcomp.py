"""Shared token intervention. Only the selected native bank is scored."""
from pathlib import Path
import json,os
from .role_b1inverse import io,t,np,nt,pv

@t.inference_mode()
def run(tag):
    io.setup();t.set_num_threads(2);r,c=nt.cached()
    k='W' if tag=='role_bsharedcomp' else 'N'
    tk=io.ROOT/'experiments/fixed_prefix_routing/tokens.json';ids=Path(__file__).with_name('native_ids.npy')
    assert io.sha(tk)==r['tok'] and io.sha(ids)==r['ids']
    l,h=json.loads(tk.read_bytes())['ids'];n={int(v):i for i,v in enumerate(np.load(ids))}
    w,z=zip(*[(i,n[a[5]]) for i,a in enumerate(l) if len(a)==8 and a[5] in n]);assert len(set(z))==355
    assert all(len(h[i])==8 and h[i][5]==l[i][5] for i in w)
    C=np.array(w if k=='W' else z);T=c[k].cuda();E=np.setdiff1d(np.arange(T.size(1)),C)
    perm=np.random.default_rng(42).permutation(E)
    Q,G=[t.cat([(100*(b.cuda()@v.T)).softmax(1) for b in c[a].split(512)]) for a,v in zip('qg',T)]
    B=pv.query(pv.rebuild(*c['W']),c['q'].cuda(),601,30.) if k=='W' else None
    g=t.from_numpy(r['g']).cuda();y=g[r['s']];rank=t.arange(1,len(g)+1,device='cuda',dtype=t.double)
    V=G[:,C].double();b=V.sum(1);a=Q[:,C].double().sum(1);assert min(a.min(),b.min())>0
    u=t.cat([x[:,E].double().sum(1) for x in Q.split(128)]);v=t.cat([x[:,E].double().sum(1) for x in G.split(128)])
    J=G[:,perm].double();G=G.double();allx=[]
    for i in range(0,len(Q),128):
        sl=slice(i,i+128);q=Q[sl].double();d=q[:,C]@V.T;f=q@G.T
        scores=[d/a[sl,None]/b,d,f,d+u[sl,None]*v/len(E),d+q[:,E]@J.T,f/b]
        if B is not None:scores.append(B[sl].double()@c['g'].cuda().double().T)
        out=[]
        for s in scores:
            hit=(g[s.argsort(dim=1,descending=True,stable=True)]==y[sl,None]).double()
            out.append(((hit.cumsum(1)/rank)*hit).sum(1)/hit.sum(1))
        allx.append(t.stack(out,1).cpu())
        if i%4096==0:print(k,i,flush=True)
    x=t.cat(allx).numpy();print(k,x.mean(0),flush=True)
    np.savez_compressed(io.OUT/(tag+'.npz'),ap=x,a=a.cpu().numpy(),b=b.cpu().numpy(),idx=C,code=io.sha(__file__),entry=io.sha(Path(__file__).with_name(tag+'.py')),ref=io.sha(io.OUT/'native_support.npz'),dev=os.environ['CUDA_VISIBLE_DEVICES'],gpu=t.cuda.get_device_name(),ck=io.visual.CHECKPOINT_SHA)
if __name__=='__main__':run(Path(__file__).stem)
