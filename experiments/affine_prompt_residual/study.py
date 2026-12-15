"""Audit the affine prompt model and exact output normalization with the fixed RGB encoder."""

import sys
from collections import defaultdict,deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.fixed_prefix_routing import replay
from tf_sbir import affine_prompt_residual as model

data,study,old = replay.data,replay.study,replay.old
PREVIOUS = Path("/kaggle/working/fixed-prefix-routing")
PLAN = ("Given the value-driven role effect, is it a common translation followed by final "
        "normalization or content specific to the noun? In the fixed text EOT residual "
        "before the last LN, reconstruct pairs using either the common prompt translation, "
        "only its noun residual, the exact original, or a permutation among equal sequence "
        "lengths. Normalize each via CLIP. In parallel use the symmetric finite product "
        "identity to split the actual logit change into mean vector, residual vector, LN "
        "scale and L2 scale effects. H1: after centering logits across the 601 names, the "
        "specific vector contributes more than half of total change in both image domains. "
        "H2: the residual alone before normalization recovers more than half the prescribed "
        "minus reversed AP change and exceeds a shared shift alone and length shuffle. "
        "H3: ignoring the two denominator changes recovers over half the directional "
        "advantage and exceeds using both denominator contributions with "
        "the common midpoint. Include a late constant which must give no preference. "
        "No parameter search, method selection, other prompts or transfer.")


def sources():
    return {**replay.sources(),**{p.relative_to(study.ROOT).as_posix():study.sha(p) for p in
             (Path(__file__),Path(model.__file__),Path(study.__file__),study.TOK)}}


def recover():
    info = data.evaluate.read(PREVIOUS/"results/text.json")
    assert info["commit"]=="bc3d929d2d8deedeefde31d70b2f3ac44fb15cab"
    assert info["sources"]["experiments/fixed_prefix_routing/tokens.json"]==study.sha(study.TOK)
    cache = PREVIOUS/"encoded/text.pt"
    assert study.sha(cache)==info["cache"]
    prior = torch.load(cache,map_location="cuda",weights_only=True)["canonical"]
    rows = [torch.tensor(s) for seq in data.evaluate.read(study.TOK)["ids"] for s in seq]
    ids = torch.nn.utils.rnn.pad_sequence(rows,batch_first=True).cuda()
    ids = F.pad(ids,(0,77-ids.shape[-1]))
    loc = study.checkpoint()
    study.fusion.check_file(loc,study.fusion.CHECKPOINT_SHA)
    text = study.native_clip.build_model(torch.jit.load(str(loc),map_location="cpu").state_dict())
    text = text.float().eval().requires_grad_(False).cuda()
    pre = []
    def fetch(layer,args):
        pre.append(args[0])
    handle = text.ln_final.register_forward_pre_hook(fetch)
    try:
        again = F.normalize(torch.cat([text.encode_text(z) for z in ids.split(128)]),dim=-1).view(2,601,-1)
    finally:
        handle.remove()
    assert not any(p.requires_grad or p.grad is not None for p in text.parameters())
    assert (prior-again).norm(dim=-1).max()<1e-4
    lengths = ids.argmax(1)
    point = torch.cat(pre)[torch.arange(len(ids),device=ids.device),lengths].view(2,601,-1).double()
    layer = text.ln_final
    assert layer.eps==1e-5 and torch.equal(lengths[:601],lengths[601:])
    tables,terms,perm = model.banks(point,layer.weight.double(),layer.bias.double(),
                                   text.text_projection.double(),lengths[:601])
    error = float((tables[0]-prior).norm(dim=-1).max())
    assert error<1e-4 and torch.isfinite(tables).all()
    word = model.centered(model.diff(tables[0]))
    v = model.centered(terms,1)
    energy = torch.stack(((v*word).sum(2),v.square().sum(2)),2)
    return tables,terms,perm,energy,error,prior


@torch.inference_mode()
def run(split,commit):
    assert split in replay.SPLITS
    data.setup()
    tables,terms,perm,word,error,canonical = recover()
    print("restored",split,error,"unchanged words",int((perm==torch.arange(601,device=perm.device)).sum()),flush=True)
    iq,ig,ql,gl,paths,classes,coverage = data.evaluate.load_split(old.cache,split)
    src = old.study.original.pilot.origin.previous.original.match(paths,ql,gl).cuda()
    photos = gl.cuda()
    arrays = dict(query_index=np.arange(len(ql)),class_id=ql.numpy(),source_id=src.cpu().numpy(),
                  perm=perm.cpu().numpy(),word_energy=word.cpu().numpy(),photo_class=gl.numpy())
    laws = {}
    for role,features in (("sketch",iq["native"]),("photo",ig["native"])):
        v,e,p = [],[],[]
        for part in features.split(256):
            x = part.double()
            v.append(model.attribution(x,terms).cpu())
            e.append(model.explained(x,tables).cpu())
            z = 100*(x@tables.flatten(0,1).transpose(1,2))
            # A constant affects raw logits but must cancel over names after softmax.
            assert (z[-2].softmax(1)-z[-1].softmax(1)).abs().max()<1e-10
            prob = z.softmax(2).float()
            prob[:2] = (100*(part@canonical.transpose(1,2))).softmax(2)
            prob[-1] = prob[-2]
            p.append(prob)
        arrays[role+"_terms"] = torch.cat(v).numpy()
        arrays[role+"_shift"] = torch.cat(e).numpy()
        laws[role] = torch.cat(p,1)
        energy = arrays[role+"_terms"].mean(0)
        print(split,role,energy[:,0]/energy[0,0],flush=True)
    pending = deque()
    pool = ThreadPoolExecutor(max_workers=2)
    hist,results = defaultdict(list),{}
    def collect():
        k,j = pending.popleft()
        hist[k].append(j.result())
    @torch.inference_mode()
    def measure(x,l,d,canonical):
        return torch.cat([data.metric(x,l,gl,split,canonical=canonical),d],1)
    for i in range(0,len(ql),64):
        sl = slice(i,i+64)
        for j,k in enumerate(model.SCORES):
            x = laws["sketch"][j,sl]@laws["photo"][j^1].T
            diag = old.study.original.pilot.origin.rows(x,src[sl],ql[sl].cuda(),photos).cpu()
            pending.append((k,pool.submit(measure,x.cpu(),ql[sl],diag,i%4096==0)))
            if len(pending)>=24:
                collect()
        if i%2048==0:
            print(split,i,flush=True)
    while pending:
        collect()
    pool.shutdown()
    for k in model.SCORES:
        x = arrays[k] = torch.cat(hist[k]).numpy()
        r = results[k] = dict(ap_p=(100*x[:,:2].mean(0,dtype=float)).tolist(),misses=int((x[:,1]==0).sum()),
                              source=int((x[:,7]<11).sum()),win=float(x[:,5].mean(dtype=float)))
        print(k,r,flush=True)
    f = data.OUT/f"shift-{split}.npz"
    np.savez_compressed(f,**arrays)
    study.write(f.with_suffix(".json"),dict(commit=commit,branch="research/affine-prompt-residual",plan=PLAN,
                split=split,classes=classes,coverage=coverage,queries=len(ql),photos=len(gl),seed=42,
                sources=sources(),terms=model.TERMS,scores=model.SCORES,device=torch.cuda.get_device_name(),
                text=study.sha(PREVIOUS/"results/text.json"),results=results,endpoint_error=error,npz_sha256=study.sha(f)))
    print(split,"ready",f.stat().st_size,flush=True)


if __name__=="__main__":
    run(*sys.argv[1:])
