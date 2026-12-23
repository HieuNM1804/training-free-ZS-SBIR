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
        idx=np.random.default_rng(42).permutation(25)
        group=torch.zeros(25,dtype=torch.long,device='cuda');group[idx[:12]]=1
        res['group']=group.cpu().numpy()
        mask=group[c,None]==group[None,:]
        assert (c.bincount()==100).all()
        partner=torch.empty(25,dtype=torch.long,device='cuda')
        for left,right in ((idx[:12],idx[12:]),(idx[12:],idx[:12])):
            partner[left]=torch.as_tensor(right[np.arange(len(left))%len(right)],device='cuda')
        assert torch.all(group!=group[partner])
        res['partner']=partner.cpu().numpy()
        for tag,base in [('same',mask),('other',~mask)]:
            # Swap only i and its matched reference k. Never alter the gallery.
            k=base.clone(); row=torch.arange(len(c),device=c.device)
            k[row,c]=tag=='other'; k[row,partner[c]]=tag=='same'
            assert torch.equal(k.sum(1),base.sum(1)) and ((k^base).sum(1)==2).all()
            denom=k.sum(1)[:,None];totals=k.double()@h
            if tag=='other':totals+=(h[:,c]-m)/99
            S,P=(totals/denom)[:,j]
            for suffix,vec in [('S',q-S),('D',q-S+P)]:
                a=name+'_'+tag+'_'+suffix
                u=normalize(vec.float())
                rows=[score.evaluate.batched_metrics((u[l:l+64]@g.T).cpu(),y[l:l+64],gl,0,100) for l in range(0,len(q),64)]
                res[a]=torch.cat(rows).numpy();print(a,res[a].mean(0,dtype=float),flush=True)
    np.savez_compressed(io.OUT/'swap_class.npz',**res,code=io.sha(__file__),gpu=torch.cuda.get_device_name(),err=err,weights=io.visual.CHECKPOINT_SHA,evaluator=io.sha(score.evaluate.__file__))

if __name__=='__main__':run()
