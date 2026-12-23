"""Development-only comparison of native CLS and fixed-prefix bias."""
from pathlib import Path
import torch,numpy as np
from torch.nn.functional import normalize
from .head_pairs import io,freeze
from experiments.ext1_visual_error_audit.mvp import score

@torch.inference_mode()
def run():
    io.setup();ck=next(Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32').rglob('ViT-B-32.pt'))
    reader=io.visual.VisualReadouts(ck);v=reader.visual;bank=io.fixed.filters(reader)
    mu,sd=[torch.tensor(a,device='cuda')[:,None,None] for a in (io.CLIP_MEAN,io.CLIP_STD)]
    desc=[];err=0.
    for role,paths in zip(('sketch','photo'),io.paths()):
        fixed=freeze.source(role)[0]['visual'].cuda();rows=[]
        for j,b in enumerate(io.threaded_batches(io.Pixels(io.CACHE/'pixels',paths),64,2,True)):
            x=b.cuda().permute(0,3,1,2).contiguous().float()/255
            z=v.conv1((x-mu)/sd).flatten(2).transpose(1,2)
            z=v.ln_pre(torch.cat((v.class_embedding.expand(len(z),1,-1),z),1)+v.positional_embedding).transpose(0,1)
            for layer in reader.blocks[:-1]:z=layer(z)
            err=max(err,float((io.fixed.read(reader,z[1:],bank)-fixed[64*j:64*(j+1)]).abs().max()))
            rows.append(normalize(v.ln_post(reader.blocks[-1](z)[0])@v.proj))
            if j%128==0:print(role,j,err,flush=True)
        desc.append((torch.cat(rows),fixed))
    assert err<1e-5
    _,gl,src=io.labels();y=gl[src];ids,j=src.unique(return_inverse=True);c=gl[ids].cuda();j=j.cuda();res={}
    for name,(q,g) in zip(('native','fixed'),zip(*desc)):
        t=torch.stack([q.double(),g[src].double()]);m=t.new_zeros(2,len(ids),512)
        m.index_add_(1,j,t/j.bincount()[j,None]);h=torch.stack([m[:,c==k].mean(1) for k in range(25)],1)
        S,P=((h.sum(1,keepdim=True)-h[:,c]+(100*h[:,c]-m)/99)/25)[:,j]
        res[name+'_gap']=(S-P).norm(dim=1).cpu().numpy()
        for key,r in zip(('base','S','D','loo'),(q,q-S,q-S+P,q-(t[0].sum(0)-q)/(len(q)-1))):
            a=name+'_'+key;res[a+'_len']=r.norm(dim=1).cpu().numpy()
            u=normalize(r.float()) if key!='base' else q
            rows=[score.evaluate.batched_metrics((u[l:l+64]@g.T).cpu(),y[l:l+64],gl,0,100) for l in range(0,len(q),64)]
            res[a]=torch.cat(rows).numpy();print(a,res[a].mean(0,dtype=float),flush=True)
    np.savez_compressed(io.OUT/'native_shift.npz',**res,code=io.sha(__file__),gpu=torch.cuda.get_device_name(),err=err,weights=io.visual.CHECKPOINT_SHA,evaluator=io.sha(score.evaluate.__file__))

if __name__=='__main__':run()
