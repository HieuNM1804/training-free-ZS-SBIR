"""Factor the native, full-prefix and patch-difference MLP effects. No inference-time labels."""
from pathlib import Path
from .radial import io,torch,np,freeze,normalize,metric
from . import native_ties as nt,refine_measure as rm,role_secant as se
from torch.nn import functional as F

def states(reader,role,paths,ref):
    v=reader.visual;last=reader.blocks[-1];V,O,op,_=freeze.cached(role)
    mean,sd=[torch.tensor(t,device='cuda')[:,None,None] for t in (io.CLIP_MEAN,io.CLIP_STD)]
    obs=[];rows=[];n=0
    hook=last.ln_2.register_forward_pre_hook(lambda mod,args:obs.append(args[0][0].clone()))
    for b in io.threaded_batches(io.Pixels(io.CACHE/'pixels',paths),64,2,True):
        x=b.cuda().permute(0,3,1,2).contiguous().float()/255
        z=v.conv1((x-mean)/sd).flatten(2).transpose(1,2)
        z=v.ln_pre(torch.cat((v.class_embedding.expand(len(z),1,-1),z),1)+v.positional_embedding).transpose(0,1)
        for block in reader.blocks[:-1]:z=block(z)
        f=last(z)[0];assert len(obs)==1
        def read(x):return normalize(v.ln_post(x)@v.proj,dim=1)
        def proj(x):return normalize((se.center(x)*v.ln_post.weight)@v.proj,dim=1)
        B=obs.pop();sl=slice(n,n+len(b));n+=len(b)
        a=O['attention'][sl].cuda().double();u=V[sl].cuda().double()
        x=(u*a[...,None]).transpose(1,2).flatten(2)
        add=F.linear(x,last.attn.out_proj.weight.double()).sum(1).float()
        h=z[0]+last.attn.out_proj(last.attn.in_proj_bias.chunk(3)[2]);t=h+add
        c=last.mlp(last.ln_2(t));r=last.mlp(last.ln_2(h));obs.clear()
        rows.append(torch.stack([read(B),read(f),read(t),read(t+c),proj(add),proj(add+c-r)]))
    hook.remove();X=torch.cat(rows,1);assert torch.equal(X[1],ref.cuda())
    print('exact',role,n,flush=True);return X.reshape(3,2,n,-1)

@torch.inference_mode()
def run():
    io.setup();torch.set_num_threads(3);r,c=nt.cached();T,mu=rm.bank(c)
    ck=next(Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32').rglob('ViT-B-32.pt'))
    assert io.sha(ck)==r['ck'];reader=io.visual.VisualReadouts(ck)
    assert not any(w.requires_grad for w in reader.visual.parameters())
    q,g=io.paths();X=states(reader,'sketch',q,c['q']);Y=states(reader,'photo',g,c['g'])
    rows=[]
    for j,tag in enumerate('NHD'):
        for kind in ('z','cos'):
            def mapping(x,i):return rm.embed(x,T[i],mu,False) if kind=='z' else x
            for si in (0,1):
                A=mapping(X[j,si],0)
                for gi in (0,1):
                    B=mapping(Y[j,gi],1)
                    S=torch.cat([(u@B.T).cpu() for u in A.split(64)])
                    assert S.isfinite().all();rows.append(se.assess(S,tag+kind+str(si)+str(gi)))
                    del S,B
                del A
    result=np.stack(rows).reshape(3,2,2,2,2,25,3)
    np.savez_compressed(io.OUT/'role_bridge.npz',a=result,code=io.sha(__file__),ck=io.sha(ck),rm=io.sha(rm.__file__),sec=io.sha(se.__file__),gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
