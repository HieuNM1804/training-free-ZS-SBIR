"""Replay frozen W0 on Ext-1 and partition each lost unit of AP."""
from pathlib import Path
import torch,numpy as np
from torch.nn.functional import normalize
from .head_pairs import io,freeze
from experiments.ext1_visual_error_audit.mvp import score

@torch.inference_mode()
def run():
    io.setup();ck=next(Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32').rglob('ViT-B-32.pt'))
    import json
    from baselines.text601_k8_sum import native_clip
    tok=io.ROOT/'experiments/fixed_prefix_routing/tokens.json'
    assert io.sha(tok)=='9be56b19c167517729e9445c31ff8a3379ef49d1af52447b86647fb4b82cc8b4'
    raw=native_clip.build_model(torch.jit.load(str(ck),map_location='cpu').state_dict()).float().eval().requires_grad_(False).cuda()
    ids=torch.zeros(1202,77,dtype=torch.long,device='cuda')
    for i,words in enumerate(json.loads(tok.read_bytes())['ids']):
        for j,row in enumerate(words):ids[601*i+j,:len(row)]=torch.tensor(row,device='cuda')
    T=normalize(torch.cat([raw.encode_text(b) for b in ids.split(128)])).view(2,601,512)
    del raw
    v,o,op,meta=freeze.cached('sketch');P=freeze.source('photo')[0]['visual'].cuda().double()
    _,gl,src=io.labels();Y=gl[src];lab=gl.cuda();ref=np.load(io.OUT/'single_ray.npz')['x'];err=0.
    vals=[];words=[];metrics=[];ranks=torch.arange(1,len(P)+1,dtype=torch.float64,device='cuda')
    for l in range(0,len(v),64):
        sl=slice(l,l+64);a=o['attention'][sl].cuda();b=a.mean(1);y=Y[sl];t=v[sl].cuda()
        def msg(t):return freeze.linear(t.transpose(1,2).flatten(2),op).double()
        M=msg(t*a[...,None]);U=msg(t);F=normalize(M.sum(1))
        err=max(err,(F-o['visual'][sl].cuda()).abs().max().item())
        def ap(x):
            idx=(x@P.T).argsort(dim=2,descending=True,stable=True)
            h=lab[idx]==y.cuda()[:,None,None]
            return (h.cumsum(2)/ranks*h).sum(2)/h.sum(2)
        um=normalize(U,dim=-1);mm=normalize(M,dim=-1)
        A=torch.cat([ap(q) for q in um.split(7,1)],1);B=torch.from_numpy(ref[sl,147:196]).cuda()
        if l%2048==0:
            torch.testing.assert_close(ap(mm[:,:2]),B[:,:2],atol=1e-8,rtol=0);print(l,err,flush=True)
        vals.append(A.cpu());words.append(torch.stack([(x@text.double().T).argmax(2).short() for x in (um,mm) for text in T],2).cpu())
        oracle=torch.where((A>B)[:,:,None],um*M.norm(dim=2,keepdim=True),M).sum(1)
        metrics.append(torch.stack([score.evaluate.batched_metrics((normalize(w.float())@P.float().T).cpu(),y,gl,0,100) for w in ((U*b[...,None]).sum(1),oracle)],1))
    assert err<1e-5
    np.savez_compressed(io.OUT/'crossover.npz',x=torch.cat(vals).numpy(),words=torch.cat(words).numpy(),metrics=torch.cat(metrics).numpy(),code=io.sha(__file__),cache=meta['sha256'],gpu=torch.cuda.get_device_name(),err=err,tokens=io.sha(tok),evaluator=io.sha(score.evaluate.__file__))
if __name__=='__main__':run()