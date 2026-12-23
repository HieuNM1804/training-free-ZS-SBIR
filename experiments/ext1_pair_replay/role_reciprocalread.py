"""Frozen readout crossover, fixed cycle as a spatial specificity diagnostic only."""
from pathlib import Path
from .radial import io,torch as t,np,normalize
from . import native_ties as nt,refine_measure as rm,role_secant as se


def extract(ck,paths,reference,rng):
    reader=io.visual.VisualReadouts(ck);v=reader.visual
    assert len(reader.blocks)==12 and not any(p.requires_grad for p in v.parameters())
    mean,sd=[t.tensor(a,device='cuda')[:,None,None] for a in (io.CLIP_MEAN,io.CLIP_STD)]
    rows=[];mid=[]
    hook=reader.blocks[-1].ln_2.register_forward_pre_hook(lambda mod,args:mid.append(args[0]))
    for b in io.threaded_batches(io.Pixels(io.CACHE/'pixels',paths),64,2,True):
        x=b.cuda().permute(0,3,1,2).contiguous().float()/255
        z=v.conv1((x-mean)/sd).flatten(2).transpose(1,2)
        z=v.ln_pre(t.cat((v.class_embedding.expand(len(z),1,-1),z),1)+v.positional_embedding).transpose(0,1)
        for block in reader.blocks:z=block(z)
        h=mid.pop();u=z-h;rows.append(t.stack([z[0],u[0],u[1:].mean(0)]))
    hook.remove();f,u,a=t.cat(rows,1).unbind(0)
    order=rng.permutation(len(f));ix=np.empty_like(order);ix[order]=np.roll(order,1)
    assert (ix!=np.arange(len(f))).all()
    b=a[ix];b=b*(a.norm(dim=1)/b.norm(dim=1))[:,None]
    err=(a.norm(dim=1)-b.norm(dim=1)).abs().max().item()
    def read(r):return t.cat([normalize(v.ln_post(x)@v.proj,dim=1) for x in r.split(64)])
    R=t.stack([read(g) for g in (f,f-a,f-(u-a),f-u,f-b,f-(u-b))])
    assert t.equal(R[0],reference.cuda());print('native exact',len(f),err,flush=True)
    return R,err

@t.inference_mode()
def run():
    io.setup();t.set_num_threads(3);r,c=nt.cached();T,mu=rm.bank(c);rng=np.random.default_rng(42)
    ck=next(Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32').rglob('ViT-B-32.pt'))
    assert io.sha(ck)==r['ck'];q,p=io.paths()
    Q,e=extract(ck,q,c['q'],rng);G,h=extract(ck,p,c['g'],rng);rows=[]
    for i in range(8):
        if i<6:x=rm.embed(Q[i],T[0],mu,False);w=rm.embed(G[i],T[1],mu,False)
        else:x=Q[i-2];w=G[i-2]
        L=t.cat([(b@w.T).cpu() for b in x.split(64)]);assert L.isfinite().all()
        rows.append(se.assess(L,str(i)));del L,x,w
    np.savez_compressed(io.OUT/'role_reciprocalread.npz',a=rows,errors=[e,h],code=io.sha(__file__),se=io.sha(se.__file__),gpu=t.cuda.get_device_name(),ck=io.sha(ck),ref=io.sha(io.OUT/'native_support.npz'),rm=io.sha(rm.__file__))
if __name__=='__main__':run()
