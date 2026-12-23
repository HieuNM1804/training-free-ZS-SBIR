"""Text-only construction of a shared support, before image retrieval."""
from pathlib import Path
import json
from baselines.text601_k8_sum import native_clip
from . import native_ties as nt, native_support as ns
from .radial import torch,np,io,normalize,metric

def responses(model,words,ids):
    rows=[words[0][:5]+[int(v),269,49407] for v in ids]+words
    size=max(map(len,rows));tokens=torch.zeros((len(rows),size),dtype=torch.long)
    for i,row in enumerate(rows):
        assert row[:5]==[49406,320,3610,539,320] and row[-1]==49407 and row[-2] in (269,1818)
        tokens[i,:len(row)]=torch.tensor(row)
    # Causal text transformer. Drop only padding after every EOS in the batch.
    for b in model.transformer.resblocks:b.attn_mask=b.attn_mask[:size,:size]
    def embed(t):
        x=model.token_embedding(t)+model.positional_embedding[:size]
        h=model.transformer(x.transpose(0,1)).transpose(0,1)
        return normalize(model.ln_final(h)[torch.arange(len(h)),t.argmax(1)]@model.text_projection)
    v=[]
    for article in (320,518):
        tokens[:,4]=article
        v.append(torch.cat([embed(b) for b in tokens.cuda().split(512)]))
    return v[0],v[1]

def measure(a,b,known):
    R=a.double()-b.double();z=R[:-len(known)];o=R[-len(known):]
    rest=known<0;ref=known[~rest]
    assert rest.sum()==246 and len(ref)==355
    direction=o[rest].mean(0)-z.mean(0)
    score=z@direction
    rank=torch.searchsorted(score[ref].sort().values,score,right=True)
    keep=(1+rank).double()/(1+len(ref))>.05
    return score,keep

@torch.inference_mode()
def run():
    io.setup();ck=next(Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32').rglob('ViT-B-32.pt'))
    assert io.sha(ck)==io.visual.CHECKPOINT_SHA
    tok=io.ROOT/'experiments/fixed_prefix_routing/tokens.json';file=Path(__file__).with_name('native_ids.npy')
    assert io.sha(tok)=='9be56b19c167517729e9445c31ff8a3379ef49d1af52447b86647fb4b82cc8b4'
    assert io.sha(file)=='d2dd8ee0a356e15508aefda8614d0f7ea5b34a4cab2d8b91d4727fcfb7dedb66'
    words=json.loads(tok.read_bytes())['ids'][0];ids=np.load(file)
    model=native_clip.build_model(torch.jit.load(str(ck),map_location='cpu').state_dict()).float().eval().requires_grad_(False).cuda()
    index={int(v):k for k,v in enumerate(ids)}
    known=torch.tensor([index.get(row[5],-1) if len(row)==8 else -1 for row in words],device='cuda')
    v,w=responses(model,words,ids);score,keep=measure(v,w,known)
    print('support',keep.sum().item(),flush=True)
    r,data=nt.cached()
    err=(v[:len(ids)].cpu()-data['N'][0]).abs().max().item()
    assert err<1.e-5
    T=data['N'].cuda()[:,keep]
    Q=(100*(data['q'].cuda()@T[0].T)).softmax(1);G=(100*(data['g'].cuda()@T[1].T)).softmax(1)
    x=ns.assess(Q,G,torch.from_numpy(r['g']),torch.from_numpy(r['s']))
    np.savez_compressed(io.OUT/'slot_support.npz',x=x,score=score.cpu().numpy(),keep=keep.cpu().numpy(),known=known.cpu().numpy(),err=err,ref=io.sha(io.OUT/'native_support.npz'),code=io.sha(__file__),ids=io.sha(file),ev=io.sha(metric.evaluate.__file__),gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
