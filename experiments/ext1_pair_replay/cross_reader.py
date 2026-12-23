"""Sketch and photo readout factorial. Fixed centering interventions are diagnostic only."""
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
    for letter,q in zip('NF',desc[0]):
        m=q.new_zeros(len(ids),512,dtype=torch.double)
        m.index_add_(0,j,q.double()/j.bincount()[j,None]);h=torch.stack([m[c==k].mean(0) for k in range(25)])
        S=((h.sum(0)-h[c]+(100*h[c]-m)/99)/25)[j]
        for side,g in zip('NF',desc[1]):
            name=letter+side
            centered=g.double()-g.double().mean(0);H=centered.T@centered/len(g)
            def sd(x):return ((x@H*x).sum(1)).sqrt()
            res[name+'_spread']=torch.stack([sd(S),sd(q-S),sd(q.double())]).cpu().numpy()
            for key,u in [('base',q),('S',normalize((q-S).float()))]:
                rows=[]
                for l in range(0,len(q),64):
                    sl=slice(l,l+64);x=u[sl]@g.T;p=src[sl].cuda()
                    v=score.evaluate.batched_metrics(x.cpu(),y[sl],gl,0,100)
                    delta=x-x.gather(1,p[:,None]);keep=(gl[None,:]==y[sl,None]).cuda()
                    def hit(m):
                        above=((delta>0)&m).sum(1);tie=((delta==0)&m).sum(1)
                        return ((10-above)/tie).clamp(0,1).cpu()
                    rows.append(torch.cat([v,hit(True)[:,None],hit(keep)[:,None]],1))
                a=name+'_'+key;res[a]=torch.cat(rows).numpy();print(a,res[a].mean(0,dtype=float),flush=True)
    np.savez_compressed(io.OUT/'cross_reader.npz',**res,code=io.sha(__file__),gpu=torch.cuda.get_device_name(),err=err,weights=io.visual.CHECKPOINT_SHA,evaluator=io.sha(score.evaluate.__file__))

if __name__=='__main__':run()
