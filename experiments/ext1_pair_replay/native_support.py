"""Controlled replacement of text support. No label-conditioned feature choices."""
from pathlib import Path
import json
from .radial import io,torch,np,freeze,normalize,metric
from . import paired_rivals as pv
from baselines.text601_k8_sum import native_clip

@torch.inference_mode()
def visual(ck):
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
        desc.append(torch.cat(rows))
    assert err<1e-5
    return desc,err

def text(raw,tab,native):
    n=601 if native is None else len(native)
    tokens=torch.zeros(2,n,77,dtype=torch.long)
    for i,words in enumerate(tab):
        if native is None:
            for j,row in enumerate(words):tokens[i,j,:len(row)]=torch.tensor(row)
        else:
            tokens[i,:,:5]=torch.tensor(words[0][:5]);tokens[i,:,5]=torch.from_numpy(native)
            tokens[i,:,6:8]=torch.tensor([269,49407])
    return normalize(torch.cat([raw.encode_text(b) for b in tokens.flatten(0,1).cuda().split(128)])).view(2,n,512)

def assess(Q,G,g,s):
    out=[];y=g[s]
    for l in range(0,len(Q),64):
        q=Q[l:l+64];score=(q@G.T).cpu()
        lab=y[l:l+len(q)]
        v=metric.evaluate.batched_metrics(score,lab,g,0,100)
        if l%4096==0:
            ref=metric.metrics.evaluate_batch(list(zip(score,lab,strict=True)),g,0,100)
            torch.testing.assert_close(v,ref,rtol=0,atol=1.e-6)
        val=((score+1)*.5).clamp(min=torch.finfo(score.dtype).eps,max=1.).topk(len(g),1,sorted=True).values
        ties=(val[:,1:]==val[:,:-1]).float().mean(1)
        out.append(torch.cat([v,ties[:,None]],1))
    res=torch.cat(out).numpy()
    print('ap p100 ties',res.astype(float).mean(0),flush=True)
    return res

def describe(X,T):
    logits=100*(X@T.T)
    prob=logits.softmax(1)
    ent=torch.cat([torch.special.entr(p).sum(1) for p in prob.split(512)])
    top=logits.argmax(1)
    return prob,top.cpu().numpy(),ent.cpu().numpy()

@torch.inference_mode()
def run():
    io.setup();ck=next(Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32').rglob('ViT-B-32.pt'))
    tok=io.ROOT/'experiments/fixed_prefix_routing/tokens.json';ids=Path(__file__).with_name('native_ids.npy')
    assert io.sha(tok)=='9be56b19c167517729e9445c31ff8a3379ef49d1af52447b86647fb4b82cc8b4'
    assert io.sha(ids)=='d2dd8ee0a356e15508aefda8614d0f7ea5b34a4cab2d8b91d4727fcfb7dedb66'
    v,err=visual(ck)
    raw=native_clip.build_model(torch.jit.load(str(ck),map_location='cpu').state_dict()).float().eval().requires_grad_(False).cuda()
    _,g,s=io.labels()
    cache=dict(q=v[0].cpu(),g=v[1].cpu(),code=io.sha(__file__),ck=io.sha(ck))
    output={}
    for key,native in [('W',None),('N',np.load(ids))]:
        T=text(raw,json.loads(tok.read_bytes())['ids'],native);cache[key]=T.cpu()
        if key=='W':
            query=pv.query(pv.rebuild(*T),v[0],601,30.)
            output['B']=assess(query,v[1],g,s)
        else:
            file=io.META/'native18.pt'
            torch.save(cache,file)
        Q,qt,qe=describe(v[0],T[0]);G,gt,ge=describe(v[1],T[1])
        output[key]=assess(Q,G,g,s)
        output.update({key+k:z for k,z in zip(('qt','qe','gt','ge'),(qt,qe,gt,ge))})
        del Q,G,T
    np.savez_compressed(io.OUT/'native_support.npz',**output,g=g.numpy(),s=s.numpy(),code=io.sha(__file__),cache=io.sha(file),images=err,tok=io.sha(tok),ids=io.sha(ids),ev=io.sha(metric.evaluate.__file__),ck=io.sha(ck),b1=io.sha(pv.__file__),gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
