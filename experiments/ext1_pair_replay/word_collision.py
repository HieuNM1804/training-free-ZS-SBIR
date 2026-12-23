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
    for l in range(0,len(Q),64):
        sl=slice(l,l+64);v=(Q[sl]@G.T).cpu()
        out.append(score.evaluate.batched_metrics(v,y[sl],gl,0,100))
        order=((1+v)*.5).clamp(min=torch.finfo(v.dtype).eps,max=1.).topk(len(G),dim=1).indices
        labels=gl[order];ok=labels==y[sl,None];agree=gt[order]==qt[sl,None]
        inv=ok.double()/den/ok.sum(1,True);bins=[];freq=[]
        for neg in (~agree,agree):
            for pos in (~agree,agree):
                b=(inv*pos).flip(1).cumsum(1).flip(1)*(~ok&neg)
                bins.append(b.sum(1));freq.append(((~ok&neg).sum(1).double()/(~ok).sum(1))*((ok&pos).sum(1)/ok.sum(1)))
        per=inv.flip(1).cumsum(1).flip(1)*~ok
        cost.append(per.new_zeros(len(v),25).scatter_add_(1,labels,per));flags.append(torch.stack(bins,1));base.append(torch.stack(freq,1))
        if l%4096==0:print('W0',l,flush=True)
    ap=torch.cat(out).numpy();cost=torch.cat(cost).numpy();flags=torch.cat(flags).numpy();base=torch.cat(base).numpy()
    print('W0',ap.mean(0,dtype=float),flags.mean(0),flush=True)
    assert err<1e-5
    np.testing.assert_allclose(1-ap[:,0].astype(float),cost.sum(1),atol=1e-6)
    np.testing.assert_allclose(flags.sum(1),cost.sum(1),atol=1e-10)
    np.testing.assert_allclose(base.sum(1),1.,atol=1e-6)
    np.savez_compressed(io.OUT/'word_collision.npz',ap=ap,cost=cost,flags=flags,base=base,qt=qt.numpy(),gt=gt.numpy(),y=y.numpy(),gl=gl.numpy(),src=src.numpy(),err=err,code=io.sha(__file__),tokens=io.sha(tok),weights=io.visual.CHECKPOINT_SHA,evaluator=io.sha(score.evaluate.__file__),gpu=torch.cuda.get_device_name())

if __name__=='__main__':run()
