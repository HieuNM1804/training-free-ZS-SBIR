"""Attempt a parameter-free pre-LN removal of the shared prompt translation."""

import sys
from pathlib import Path
from collections import defaultdict

import torch
import numpy as np
from torch.nn import functional as F

from experiments.affine_prompt_residual import study
from experiments.layernorm_fiber import routes
from tf_sbir.local_agreement_retrieval import local_agreement
from tf_sbir import static_patch_read, residual_word_exchange


old,ref,data = study.old,study.replay,study.data
PLAN = ("After the role audit, remove only the common D to P displacement in the text "
        "EOT state before LayerNorm, symmetrically preserving the midpoint for each "
        "word. Rebuild the 601-name B1 geometry and both lexical paths. One candidate, "
        "specific. Cross replacement of the B1 geometry vs both lexical readouts, include "
        "a shared-only control and fixed-word-length shuffle. Use the same fixed positions "
        "of the 32-query-per-class panel. Require both APs >75, gain over the unmodified "
        "system on equal-split AP, average source wins no lower and total class misses "
        "no greater, AP above both controls. Do not select a different variant. No TU.")
KEYS = ("canonical","specific","shared","shuffle","only_b1","only_lexical")


def sources():
    return {**study.sources(),**{p.relative_to(study.study.ROOT).as_posix():study.study.sha(p)
            for p in (Path(__file__),Path(routes.__file__),Path(static_patch_read.__file__),
                      Path(residual_word_exchange.__file__))}}


@torch.inference_mode()
def capture(model,names,role,readers):
    # The same native image, patches and Gaussian are shared by every counterfactual.
    packed = defaultdict(list)
    extra = []
    def hook(_,args,out):
        extra.append(static_patch_read.read(model.reader,out[1:],model.filters))
    handle = model.reader.blocks[-2].register_forward_hook(hook)
    try:
        for i,b in enumerate(old.old.batches(names)):
            c,m,u,_,mass,total,values,cov = model._read(b)
            assert len(extra)==1
            packed["visual"].append(F.normalize((extra.pop()-model.mean)@model.white))
            packed["logdet"].append(cov[2].cuda())
            h,_ = routes.candidate(model.fiber,c,m,"exchange")
            if role=="sketch":
                packed["inverse"].append(cov[1].cuda())
                for k,reader in readers.items():
                    prior = reader.nouns.prior(h,601,10).float()
                    p = local_agreement(u,h,prior,mass,total,values,reader.nouns.draw)
                    packed[k+"_lexical"].append(p)
                    point = F.normalize(reader.nouns.prior(h,601,30).float()@reader.nouns.dual_atoms)
                    packed[k+"_point"].append(point)
            else:
                packed["covariance"].append(cov[0].cuda())
                packed["point"].append(F.normalize(h@model.nouns.white))
                for k,reader in readers.items():
                    words = reader.nouns.photo
                    raw = (100*(u@words.T)).softmax(1)
                    shift = 100*((h-u)@words.T)
                    packed[k+"_lexical"].append((raw.clamp_min(1e-35).log()+shift).softmax(1))
            if i%160==0:
                print(role,i,flush=True)
    finally:
        handle.remove()
    return {k:torch.cat(v) for k,v in packed.items()}


def pick(z,k,reader,role):
    branch = "inverse" if role=="sketch" else "covariance"
    index = dict(visual=z["visual"],logdet=z["logdet"],lexical=z[k+"_lexical"],
                 point=z[k+"_point"] if role=="sketch" else z["point"])
    index[branch] = z[branch]
    index.update(old.api.index(index["lexical"],reader.axes_by_name))
    return index


@torch.inference_mode()
def run(s,commit):
    assert s in ref.SPLITS
    data.setup()
    tables,_,_,_,err,base = study.recover()
    original = old.api.ConditionalNameRetrieval(study.study.checkpoint(),data.base.REF/"anchors.pt",
                                               old.old.fixed_bank())
    banks = dict(canonical=base,specific=tables[2].float(),shared=tables[1].float(),shuffle=tables[3].float())
    geometry = {k:ref.geo.rebuild(*v) for k,v in banks.items()}
    route = {}
    for k in KEYS:
        names = "canonical" if k=="only_b1" else "specific" if k=="only_lexical" else k
        basis = "canonical" if k=="only_lexical" else "specific" if k=="only_b1" else k
        route[k] = ref.geo.use(original,banks[names],geometry[basis])
    _,_,ql,gl,paths,classes,coverage = data.evaluate.load_split(old.cache,s)
    idx = old.study.original.probe.pilot(paths["sketch"])
    src = old.study.original.pilot.origin.previous.original.match(paths,ql,gl)[idx].cuda()
    q = capture(original,[paths["sketch"][i] for i in idx],"sketch",route)
    g = capture(original,paths["photo"],"photo",route)
    torch.testing.assert_close(g["only_b1_lexical"],g["canonical_lexical"])
    torch.testing.assert_close(g["only_lexical_lexical"],g["specific_lexical"])
    torch.testing.assert_close(q["only_b1_point"],q["specific_point"])
    torch.testing.assert_close(q["only_lexical_point"],q["canonical_point"])
    assert not any(t.requires_grad or t.grad is not None for t in original.reader.visual.parameters())
    arrays = dict(class_id=ql[idx].numpy(),query_index=idx,source_id=src.cpu().numpy())
    results = {}
    for k,reader in route.items():
        a,b = pick(q,k,reader,"sketch"),pick(g,k,reader,"photo")
        hist = []
        for i in range(0,len(idx),64):
            sl = slice(i,i+64)
            score = reader.scores({name:y[sl] for name,y in a.items()},b)
            diag = old.study.original.pilot.origin.rows(score,src[sl],ql[idx[sl]].cuda(),gl.cuda())
            ap = data.metric(score.cpu(),ql[idx[sl]],gl,s,canonical=i==0)
            hist.append(torch.cat((ap,diag.cpu()),1))
        x = arrays[k] = torch.cat(hist).numpy()
        assert np.isfinite(x).all()
        r = results[k] = dict(**old.study.original.summarize(x),win=float(x[:,5].mean(dtype=float)))
        print(k,r,flush=True)
    f = data.OUT/f"pilot-{s}.npz"
    np.savez_compressed(f,**arrays)
    prior = data.evaluate.read(study.PREVIOUS/f"results/explicit-{s}.json")
    assert prior["coverage"]==coverage and prior["classes"]==classes
    meta = {k:prior[k] for k in ("text","classes","split","seed","coverage","photos","queries","anchors","bank")}
    meta.update(commit=commit,branch="research/affine-prompt-residual",plan=PLAN,keys=KEYS,sources=sources(),
                results=results,endpoint_error=err,device=torch.cuda.get_device_name(),npz_sha256=study.study.sha(f))
    study.study.write(f.with_suffix(".json"),meta)
    print("ready",s,f.stat().st_size,flush=True)


if __name__=="__main__":
    run(*sys.argv[1:])
