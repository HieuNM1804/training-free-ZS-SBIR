"""One native CLIP vocabulary, no external name list or group weighting."""
from pathlib import Path
import hashlib
import numpy as np
import torch as t
from torch.nn.functional import normalize

IDS=Path(__file__).with_name('native_ids.npy')
SHA='d2dd8ee0a356e15508aefda8614d0f7ea5b34a4cab2d8b91d4727fcfb7dedb66'

def prompts():
    if hashlib.sha256(IDS.read_bytes()).hexdigest()!=SHA:
        raise ValueError('Unexpected CLIP token list')
    ids=t.from_numpy(np.load(IDS)).long()
    assert ids.unique().numel()==len(ids)==32875
    # Fixed templates for drawings and photos, in CLIP BPE IDs.
    tokens=t.zeros(2,len(ids),77,dtype=t.long)
    tokens[:,:,:5]=t.tensor([[49406,320,3610,539,320],[49406,320,1125,539,518]])[:,None,:]
    tokens[:,:,5]=ids
    tokens[:,:,6:8]=t.tensor([269,49407])
    return tokens

@t.inference_mode()
def text_bank(clip):
    assert not clip.training
    device=next(clip.parameters()).device
    chunks=[clip.encode_text(x.to(device)).float() for x in prompts().flatten(0,1).split(128)]
    return normalize(t.cat(chunks),dim=-1).view(2,32875,512)

@t.inference_mode()
def embed(unit_cls,role_bank):
    assert role_bank.shape==(32875,512) and unit_cls.size(-1)==512
    return (100*(unit_cls@role_bank.T)).softmax(-1)

@t.inference_mode()
def run():
    from .radial import io,metric
    from baselines.text601_k8_sum import native_clip
    io.setup()
    path=io.META/'native18.pt'
    ck=next(Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32').rglob('ViT-B-32.pt'))
    assert io.sha(ck)==io.visual.CHECKPOINT_SHA
    raw=native_clip.build_model(t.jit.load(str(ck),map_location='cpu').state_dict()).float().eval().requires_grad_(False).cuda()
    T=text_bank(raw)
    del raw
    # Only the frozen visual CLS arrays are used from this archive.
    cache=t.load(path,weights_only=True,map_location='cpu',mmap=True)
    Q,G=[embed(cache[k].cuda(),bank) for k,bank in zip(('q','g'),T)]
    print('native',Q.shape,G.shape,flush=True)
    assert (len(Q),len(G))==(14179,17100)
    for v in (Q,G): t.testing.assert_close(v.sum(-1),t.ones_like(v[:,0]),rtol=0,atol=2e-6)
    names,g,s=io.labels()
    y=g[s]
    examples=[13437,4893,6628]
    out={};results=[]
    for i in range(0,len(Q),64):
        sl=slice(i,i+64)
        scores=(Q[sl]@G.T).cpu()
        row=[]
        for h,k in [(0,100),(200,200)]:
            a=metric.evaluate.batched_metrics(scores,y[sl],g,h,k)
            if i%4096==0:
                b=metric.metrics.evaluate_batch(list(zip(scores,y[sl],strict=True)),g,h,k)
                t.testing.assert_close(a,b,atol=1e-6,rtol=0)
            row.append(a)
        results.append(t.cat(row,1))
        for j in examples:
            if not i<=j<i+len(scores):continue
            score=scores[j-i]
            order=((score+1.)*.5).topk(len(g)).indices
            yes=g[order]==y[j]
            ids=t.stack((order[yes][0],order[~yes][0],s[j]))
            prod=Q[j]*G[ids]
            terms=prod.topk(6,1).indices
            x=dict(ids=ids,ranks=order.argsort()[ids]+1,scores=score[ids],terms=terms,sk=Q[j][terms],ph=G[ids].gather(1,terms),qt=Q[j].argmax(),qx=Q[j].max(),sum64=prod.double().sum(1))
            for k,a in x.items():out[k+str(j)]=a.cpu().numpy()
        if i%4096==0:print(i,flush=True)
    x=t.cat(results).numpy()
    print('N',x.mean(0,dtype=float),flush=True)
    np.savez_compressed(io.OUT/'role_zsingle.npz',**out,x=x,examples=examples,names=names,g=g.numpy(),s=s.numpy(),code=io.sha(__file__),ids=SHA,ck=io.sha(ck),cache=io.sha(path),ev=io.sha(metric.evaluate.__file__),metric=io.sha(metric.metrics.__file__),gpu=t.cuda.get_device_name(),seed=42)

if __name__=='__main__':run()
