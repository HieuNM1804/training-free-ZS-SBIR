"""Photo competition in W0, Ext-1 only."""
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
    q,g=[100*(u[0]@t.T) for u,t in zip(desc,T)]
    assert err<1e-5
    cache=io.META/'native_logits.pt'
    torch.save(dict(q=q.cpu(),g=g.cpu(),T=T.cpu(),s=desc[0][0].cpu(),p=desc[1][0].cpu()),cache)
    Q,G=q.softmax(1),g.softmax(1)
    x=g.double()-g.double().mean(1,True);D=x.logsumexp(1)
    _,gl,src=io.labels();y=gl[src];out=[];metrics=[];test=0.
    for l in range(0,len(Q),64):
        sl=slice(l,l+64);v=(Q[sl]@G.T).cpu()
        metrics.append(score.evaluate.batched_metrics(v,y[sl],gl,0,100))
        u=q[sl].double().softmax(1)
        N=(u@x.exp().T).log();W=N-D
        test=max(test,float(((u@x.softmax(1).T).log()-W).abs().max()))
        a,b=[z.argsort(1,descending=True).argsort(1)+1 for z in (W,N)]
        hit=gl.cuda()[None,:]==y[sl,None].cuda();P=hit.sum(1);n=int(P.max())
        ids=hit.int().topk(n,1).indices
        total=W.new_zeros(len(W),8)
        for j in ids.split(32,1):
            ok=hit.gather(1,j);ra,rb=[z.gather(1,j) for z in (a,b)]
            t=(x[j]+q[sl,None,:]).argmax(2)==g.argmax(1)[j]
            ma=(a[:,None,:]<ra[:,:,None])&~hit[:,None,:]
            mb=(b[:,None,:]<rb[:,:,None])&~hit[:,None,:]
            both=(ma&mb).sum(2);data=[]
            for mask,r in ((ma,ra),(mb,rb)):
                c=mask.sum(2);w=ok.double()/P[:,None]/r
                data.extend([(c-both)*w*t,(c-both)*w*~t,both*w,ok.double()/P[:,None]*(r-c)/r])
            total+=torch.stack(data,2).sum(1)
        out.append(total.cpu())
        if l%2048==0:print('audit',l,flush=True)
    z=torch.cat(out).numpy();print(z.mean(0),test,flush=True);assert test<1e-9
    np.testing.assert_allclose(z.reshape(-1,2,4).sum(2),1.,atol=1e-12)
    np.savez_compressed(io.OUT/'competition_loss.npz',x=z,ap=torch.cat(metrics).numpy(),y=y.numpy(),err=err,test=test,cache=io.sha(cache),code=io.sha(__file__),tokens=io.sha(tok),weights=io.visual.CHECKPOINT_SHA,evaluator=io.sha(score.evaluate.__file__),gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
