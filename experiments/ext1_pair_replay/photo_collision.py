"""Replay frozen W0 on Ext-1 and partition each lost unit of AP."""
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
    import json
    from baselines.text601_k8_sum import native_clip
    tok=io.ROOT/'experiments/fixed_prefix_routing/tokens.json'
    assert io.sha(tok)=='9be56b19c167517729e9445c31ff8a3379ef49d1af52447b86647fb4b82cc8b4'
    raw=native_clip.build_model(torch.jit.load(str(ck),map_location='cpu').state_dict()).float().eval().requires_grad_(False).cuda()
    ids=torch.zeros(1202,77,dtype=torch.long,device='cuda')
    for i,words in enumerate(json.loads(tok.read_bytes())['ids']):
        for j,row in enumerate(words):ids[601*i+j,:len(row)]=torch.tensor(row,device='cuda')
    T=normalize(torch.cat([raw.encode_text(b) for b in ids.split(128)])).view(2,601,512)
    Q,G=[(100*(u[0]@text.T)).softmax(1) for u,text in zip(desc,T)]
    qt,gt=[u.argmax(1).cpu() for u in (Q,G)]
    _,gl,src=io.labels();y=gl[src];out=[];cost=[];flags=[];base=[]
    den=torch.arange(1,len(G)+1,dtype=torch.float64)
    from . import ref_bilinear as bl
    from itertools import combinations
    j=torch.tensor([p for k in src.unique() for p in combinations((src==k).nonzero().flatten().tolist(),2)])
    X=torch.empty((2,2,len(Q),len(G)),device='cuda');loss=[]
    M,_,_=bl.messages('sketch');p=normalize(bl.signed_root(desc[1][1]))
    for l in range(0,len(Q),64):
        sl=slice(l,l+64);a=M[sl];A=normalize(bl.signed_root(a.mT@a).flatten(1)).view(-1,512,512)
        full=torch.cat([((A@z.T)*z.T).sum(1) for z in p.split(1024)],1)
        s=torch.stack([Q[sl]@G.T,full]).cpu()
        order=((1+s)*.5).clamp(min=torch.finfo(s.dtype).eps,max=1.).topk(len(G),dim=2).indices
        hit=(gl[order]==y[sl,None]).double();v=hit/den/hit.sum(2,True)
        n=v.flip(2).cumsum(2).flip(2)*(1-hit);r=v*(1-hit).cumsum(2)
        torch.testing.assert_close(n.sum(2),r.sum(2));loss.append(n.sum(2))
        x=torch.stack([n,r]);x=x/x.sum(3,True);assert x.isfinite().all()
        X[:,:,sl]=torch.zeros_like(x).scatter_(3,order.expand_as(x),x).cuda().float()
        if l%4096==0:print(l,flush=True)
    L=torch.cat(loss,1).numpy()
    ref=np.stack([np.load(io.OUT/'word_collision.npz')['cost'].sum(1),np.load(io.OUT/'gram_common.npz')['x'][2].sum(1)])
    diff=abs(L-ref).max();print('err',diff);assert diff<1e-5
    def stats(D):
        rows=[]
        for idx in j.cuda().split(128):
            u,v=(D[:,:,idx[:,0]].double()-D[:,:,idx[:,1]].double()).unbind(1)
            rows.append(.5*torch.stack([(u*v).sum(2),u.square().sum(2),v.square().sum(2)],-1))
        return torch.cat(rows,1).cpu().numpy()
    out=[stats(X)]
    for k in [gl,gl*601+gt]:
        _,b,c=k.unique(return_inverse=True,return_counts=True);Z=X.new_zeros(*X.shape[:3],len(c))
        Z.scatter_add_(3,b.cuda().expand_as(X),X);out.append(stats(Z/c.cuda().sqrt()))
    print(np.stack(out).mean(2),flush=True)
    np.savez_compressed(io.OUT/'photo_collision.npz',x=out,pairs=j,err=diff,code=io.sha(__file__),gram=io.sha(bl.__file__),gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
