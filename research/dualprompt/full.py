"""Confirm the fixed low-novelty control on both complete Sketchy query sets."""
from pathlib import Path
import sys,json,hashlib,time
import torch
from torch.nn.functional import normalize
P=Path('/kaggle/working/clip-rank');O=P/'dualprompt-sbir-control'
sys.path[:0]=[str(P/'contour-occupancy'),str(P/'residual-evidence-audit'),str(P/'runtime-recovery')]
from data import load,evaluate,summary
from native_clip import build_model
from prompts import OfflineTokenizer

@torch.inference_mode()
def main(split):
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;start=time.time()
    assert (O/(split+'-verification.json')).is_file()
    classes=json.loads((P/'sketchy/classes.json').read_text())[split]
    paths,ql,q=load('sketch',classes);_,gl,g=load('photo',classes);q=q.cuda();g=g.cuda()
    records=json.loads((O/(split+'-prompts.json')).read_text())
    tokenizer=OfflineTokenizer(P);jit=torch.jit.load('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt',map_location='cpu')
    model=build_model(jit.state_dict()).float().cuda().eval().requires_grad_(False);del jit
    base={r:torch.load(P/(r+'.pt'),weights_only=True).cuda() for r in ('drawing','photo')}
    corr={};add={}
    for r in base:
        tokens=tokenizer(records[r]['correlative']).cuda()
        corr[r]=torch.cat([normalize(model.encode_text(t).float(),dim=-1) for t in tokens.split(128)])
        add[r]=torch.stack([normalize(base[r][[i]+ctx].sum(0),dim=0) for i,ctx in enumerate(records[r]['contexts'])])
    assert all(not p.requires_grad and p.grad is None for p in model.parameters());del model
    results={};saved={};baseline=None
    for name,bank in [('baseline',base),('dualprompt_core',{r:(base[r]+corr[r])/2 for r in base}),('additive_context',{r:(base[r]+add[r])/2 for r in base})]:
        qp=(100*q@bank['drawing'].T).softmax(-1).mean(1);gp=(100*g@bank['photo'].T).softmax(-1)
        ap,precision=evaluate(qp,gp,ql,gl,split)
        results[name]=summary(ap,precision,baseline);saved[name+'_ap']=ap;saved[name+'_precision']=precision
        if baseline is None:baseline=ap
        print(name,json.dumps(results[name]),flush=True)
    delta=100*(saved['dualprompt_core_ap']-saved['additive_context_ap'])
    rng=torch.Generator().manual_seed(732)
    byclass=torch.stack([delta[ql==c].mean() for c in range(len(classes))])
    boot=byclass[torch.randint(len(classes),(5000,len(classes)),generator=rng)].mean(1)
    compare=dict(delta_mean=float(delta.mean()),paired_se=float(delta.std()/len(delta)**.5),class_bootstrap95=torch.quantile(boot,torch.tensor([.025,.975])).tolist(),class_macro_delta=float(byclass.mean()))
    torch.save(saved,O/(split+'-full.pt'))
    out=dict(split=split,queries=len(q),gallery=len(g),reports=results,composition_vs_additive=compare,seconds=time.time()-start,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),novelty='low',gradients=False,training=False,
        query_paths_sha256=hashlib.sha256('\n'.join(paths).encode()).hexdigest())
    (O/(split+'-full.json')).write_text(json.dumps(out,indent=2));print('DONE',json.dumps(out),flush=True)

if __name__=='__main__':main(sys.argv[1])
