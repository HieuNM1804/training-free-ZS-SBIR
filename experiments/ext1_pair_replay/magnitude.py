"""Separate direction of bias, its relative spread and the query-dependent direction."""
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
    for role,paths in [('sketch',io.paths()[0])]:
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
    g=freeze.source('photo')[0]['visual'].cuda();gc=g.double()-g.double().mean(0);H=gc.T@gc/len(g)
    def spread(x):return ((x@H*x).sum(1,keepdim=True)).sqrt()
    R=[];D=[];A=[]
    for q in desc[0]:
        m=q.new_zeros(len(ids),512,dtype=torch.double)
        m.index_add_(0,j,q.double()/j.bincount()[j,None]);h=torch.stack([m[c==k].mean(0) for k in range(25)])
        s=((h.sum(0)-h[c]+(100*h[c]-m)/99)/25)[j]
        a=spread(s);b=spread(q-s);R.append((q-s)/b);D.append(s/a);A.append(a/b)
    old=np.load(io.OUT/'cross_reader.npz');err2=0.
    for k in range(8):
        u=normalize(R[k//4]+D[(k//2)%2]*A[k%2]).float();rows=[];ties=0
        if k in (0,7):
            err2=max(err2,float((u-desc[0][k//7]).abs().max()));assert err2<1e-6
            ref=old['NF_base' if k==0 else 'FF_base']
        for l in range(0,len(u),64):
            sl=slice(l,l+64);x=u[sl]@g.T;p=src[sl].cuda()
            delta=x-x.gather(1,p[:,None]);keep=(gl[None,:]==y[sl,None]).cuda()
            above=((delta>0)&keep).sum(1);tie=((delta==0)&keep).sum(1)
            cut=(above<10)&(above+tie>10);ties+=int(cut.sum());hit=(above<10).float()-.5*cut.float()
            v=torch.tensor(ref[sl,0]) if k in (0,7) else score.evaluate.batched_metrics(x.cpu(),y[sl],gl,0,100)[:,0]
            rows.append(torch.stack([v,hit.cpu()],1))
        name=format(k,'03b');res[name]=torch.cat(rows).numpy();res[name+'_tie']=ties
        print(name,res[name].mean(0,dtype=float),ties,flush=True)
    np.savez_compressed(io.OUT/'magnitude.npz',**res,code=io.sha(__file__),gpu=torch.cuda.get_device_name(),err=err,err2=err2,old=io.sha(io.OUT/'cross_reader.npz'),ratio=torch.cat(A,1).cpu().numpy())

if __name__=='__main__':run()
