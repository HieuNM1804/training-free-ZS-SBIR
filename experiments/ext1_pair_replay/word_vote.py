"""Replay frozen W0 on Ext-1 and sample AP inversions and separate leading and remaining votes."""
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
    _,gl,src=io.labels();y=gl[src];out=[];loss=[];rng=[np.random.default_rng(v) for v in (42,43)]
    for l in range(0,len(Q),64):
        sl=slice(l,l+64);v=(Q[sl]@G.T).cpu();n=len(v)
        order=((v+1)*.5).clamp(min=torch.finfo(v.dtype).eps,max=1.).topk(len(G),dim=1).indices.numpy()
        head=qt[sl].cuda();q=Q[sl].double();peak=q.gather(1,head[:,None]);q.scatter_(1,head[:,None],0.)
        right=(q@G.double().T).cpu().numpy();left=(peak*G[:,head].T.double()).cpu().numpy()
        for t,ids in enumerate(order):
            hit=gl.numpy()[ids]==int(y[l+t]);p=ids[hit];neg=ids[~hit];count=np.flatnonzero(hit)-np.arange(len(p))
            weight=count/((np.flatnonzero(hit)+1)*len(p));loss.append(weight.sum());assert loss[-1]>0
            cum=weight.cumsum();bins=[];token=qt[l+t].item()
            for rd in rng:
                a=np.searchsorted(cum,rd.random(2048)*cum[-1],side='right');b=rd.integers(count[a]);u=p[a];z=neg[b]
                h=left[t,z]-left[t,u];k=right[t,z]-right[t,u]
                group=(gt.numpy()[z]==token)*2+(gt.numpy()[u]==token)
                votes=(np.sign(h).astype(int)+1)*3+np.sign(k).astype(int)+1
                bins.append(np.bincount(group*9+votes,minlength=36).reshape(4,3,3))
            out.append(bins)
        if l%4096==0:print('vote',l,flush=True)
    hist=np.array(out,dtype=np.int16);a=np.load(io.OUT/'word_collision.npz');e=abs(a['cost'].sum(1)-loss).max()
    print(hist.shape,e,hist.sum((0,1,2)),flush=True);assert e<1e-7 and err<1e-5
    np.savez_compressed(io.OUT/'word_vote.npz',loss=loss,hist=hist,err=err,code=io.sha(__file__),ref=io.sha(io.OUT/'word_collision.npz'),gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
