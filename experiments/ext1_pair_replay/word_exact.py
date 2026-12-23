"""Replay frozen W0 on Ext-1 and count all AP inversions and separate leading and remaining votes."""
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
    _,gl,src=io.labels();y=gl[src];out=[];loss=[];caps=[];counts=[]
    for l in range(0,len(Q),64):
        sl=slice(l,l+64);v=(Q[sl]@G.T).cpu();n=len(v)
        order=((v+1)*.5).clamp(min=torch.finfo(v.dtype).eps,max=1.).topk(len(G),dim=1).indices.numpy()
        head=qt[sl].cuda();q=Q[sl].double();peak=q.gather(1,head[:,None]);q.scatter_(1,head[:,None],0.)
        right=(q@G.double().T).cpu().numpy();left=(peak*G[:,head].T.double()).cpu().numpy()
        m=torch.as_tensor(order,device='cuda')
        a,b=[torch.as_tensor(u,device='cuda').gather(1,m) for u in (left,right)]
        hit=gl.cuda()[m]==y[sl,None].cuda();P=hit.sum(1);size=int(P.max())
        rr=torch.arange(len(G),device='cuda')[None,:].expand_as(hit)
        idx=torch.where(hit,rr,len(G)).topk(size,dim=1,largest=False,sorted=True).values
        ok=idx<len(G);idx=idx.clamp_max(len(G)-1);neg=(~hit)[:,None,:]
        pieces=[];mid=a+b
        for ix in idx.split(32,1):
            u,r,h=[z.gather(1,ix)[:,:,None] for z in (a,b,mid)]
            A=a[:,None,:]>u;B=b[:,None,:]>r;M=mid[:,None,:]>h
            C=a[:,None,:]<u;D=b[:,None,:]<r
            prior=neg & (rr[:,None,:]<ix[:,:,None])
            pieces.append(torch.stack([val.sum(2,dtype=torch.int32) for val in (
                neg&A&B,neg&B&M,neg&A&M,prior&A&B,prior&A&D,prior&C&B,prior&C&D,
                prior&(~((A|C)&(B|D))))],2))
        all_counts=torch.cat(pieces,1);inversions=all_counts[:,:,3:]*ok[:,:,None]
        counts.append(inversions.sum(1).cpu())
        weight=ok.double()/(P[:,None]*(idx+1))
        out.append((inversions*weight[:,:,None]).sum(1).cpu())
        vals=all_counts[:,:,:3].masked_fill(~ok[:,:,None],len(G)+1).sort(1).values
        j=torch.arange(1,size+1,device='cuda',dtype=torch.float64)[None,:,None]
        caps.append((((j/(j+vals))*ok[:,:,None]).sum(1)/P[:,None]).cpu())
        if l%2048==0:print('count',l,flush=True)
    x,cap,cnt=[torch.cat(u).numpy() for u in (out,caps,counts)]
    e=abs(np.load(io.OUT/'word_collision.npz')['cost'].sum(1)-x.sum(1)).max()
    print(e,x.mean(0),cap.mean(0),cnt.sum(0),flush=True);assert e<1e-7 and err<1e-5
    np.savez_compressed(io.OUT/'word_exact.npz',x=x,caps=cap,counts=cnt,code=io.sha(__file__),ref=io.sha(io.OUT/'word_vote.npz'),gpu=torch.cuda.get_device_name(),err=e)
if __name__=='__main__':run()
