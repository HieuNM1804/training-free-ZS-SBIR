"""Test a word axis against its orthogonal directions on the existing full index."""

import argparse
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from experiments.spatial_evidence_crossover import study as prior
from tf_sbir import conditional_spatial_axis as model, spatial_projection_parts as parts
from tf_sbir.text_visual_fusion import TextQuery

ex, data = prior.ex, prior.data
original = ex.original
BRANCH = "research/conditional-spatial-axis"
PLAN = ("On the observed 3D photo subspace, test a candidate word versus the mean of its "
        "orthogonal directions. Use its second angular moment times the measured projection "
        "energy. Primary locked axis, no tuning. Also test native B1 with raw lexical laws, "
        "reversed sign, along only, isotropic, photo marginal, word shuffle, energy and ring "
        "controls. Full locked trial only if pilot AP >75 on each split, mean AP above own, "
        "shuffled and marginal and mean within-class wins above own, shuffled and reversed, "
        "and at least as many source hits overall as own. No control promoted. Full requires "
        "mean AP above earlier conditional-name model before independent pixel replay. "
        "No TU before independent lock.")


def sources():
    return {**ex.sources(), **original.common.sources(Path(__file__), Path(model.__file__),
            Path(prior.__file__), Path(prior.model.__file__), Path(parts.__file__))}


@torch.inference_mode()
def run(split, commit, phase="pilot"):
    data.setup()
    ex.CACHE = Path("/kaggle/working/spatial-evidence-crossover/encoded")
    q, g, m = prior.load(split)
    nq, ng, ql, gl, paths, classes, coverage = data.evaluate.load_split(data.base.CACHE, split)
    assert m["coverage"]==coverage and m["encoder_commit"]=="621273d1524074559d71441868d068a0a2e6ce4e"
    ids = original.probe.pilot(paths["sketch"]) if phase=="pilot" else np.arange(len(ql))
    src = original.pilot.origin.previous.original.match(paths, ql, gl)[ids].cuda()
    q = {k:v[ids] for k,v in q.items()}
    raw_q, raw_g = nq["native"][ids], ng["native"]
    text = data.base.historical()(TextQuery(data.ROOT/"baselines/text601_k8_sum/constants.pt"),raw_q,601,30)
    words = data.word_banks()
    draw = (100*(raw_q@words["source"].T)).log_softmax(-1).exp()
    photo = (100*(raw_g@words["target"].T)).log_softmax(-1).exp()
    wrong = torch.randperm(601,generator=torch.Generator().manual_seed(42)).cuda()
    shell = parts.rings(wrong.device)
    matrix = (g["basis"]@g["basis"].transpose(1,2)).flatten(1)
    keys = [key for key in model.KEYS if phase=="pilot" or key.startswith("locked_")]
    hist, results = defaultdict(list), {}
    pool = ThreadPoolExecutor(max_workers=2)
    pending = deque()
    max_error = torch.zeros(4,device="cuda")

    @torch.inference_mode()
    def measure(score, labels, diag, canonical):
        return torch.cat((data.metric(score, labels, gl, split, canonical=canonical), diag),1)

    def collect():
        tag, future = pending.popleft()
        hist[tag].append(future.result())

    for i in range(0,len(ids),32):
        sl = slice(i,i+32)
        kl = ex.prev.reflected_retrieval.gaussian.divergence(q["inverse"][sl],q["logdet"][sl],
                                                             g["covariance"],g["logdet"])
        geom = ((q["point"][sl]@g["point"].T+q["visual"][sl]@g["visual"].T)/2)*(-kl).exp()
        arms = [("locked",geom,q["law"][sl,6],g["law"][:,3])]
        if phase=="pilot":
            arms.append(("native",text[sl]@raw_g.T,draw[sl],photo))
        ring = parts.radial(q["detail"][sl],shell).flatten(1).float()@matrix.T
        panels = defaultdict(list)
        for j in range(0,len(gl),512):
            ix = slice(j,j+512)
            moment, energy = model.angular(q["detail"][sl],g["basis"][ix],g["profile_p"][ix])
            for name, score, p, y in arms:
                out = model.scores(p,y[ix],score[:,ix],moment,energy,wrong,ring[:,ix])
                error = torch.stack(((out["axis"]+out["axis_reversed"]-2*out["own"]).abs().max(),
                                     (out["axis"]-out["own"]-1.5*(out["along"]-out["isotropic"])).abs().max(),
                                     (moment-energy[:,:,None]).amax(),(-moment-energy[:,:,None]/2).amax()))
                max_error = torch.maximum(max_error,error)
                for k,v in out.items():
                    panels[name+"_"+k].append(v)
        labels = ql[ids[sl]]
        for key in keys:
            s = torch.cat(panels[key], 1)
            assert torch.isfinite(s).all()
            diag = original.pilot.origin.rows(s,src[sl],labels.cuda(),gl.cuda()).cpu()
            pending.append((key,pool.submit(measure,s.cpu(),labels,diag,i%4096==0)))
            if len(pending)>=28:
                collect()
        if i%512==0:
            print(split,"queries",i,flush=True)
    while pending:
        collect()
    pool.shutdown()
    assert max_error.max()<2e-6
    arrays = dict(query_index=ids, class_id=ql[ids].numpy(), source_id=src.cpu().numpy())
    for k in keys:
        z = arrays[k] = torch.cat(hist[k]).numpy()
        results[k] = dict(**original.summarize(z),win=float(z[:,5].mean(dtype=float)))
        print(k,results[k],flush=True)
    f = data.OUT/f"axis-{phase}-{split}.npz"
    np.savez_compressed(f, **arrays)
    m.update(branch=BRANCH, sources=sources(), commit=commit, keys=keys, errors=max_error.tolist(),
             phase=phase, panel=len(ids), results=results, test=PLAN,
             columns=("AP","P",*original.pilot.origin.SINGLES), npz_sha256=data.encode.sha(f))
    data.encode.write_json(f.with_suffix(".json"),m)
    print("ready",split,f.stat().st_size)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=("sketchy_1", "sketchy_2"))
    parser.add_argument("commit")
    parser.add_argument("--phase", choices=("pilot","full"), default="pilot")
    opts = parser.parse_args()
    run(opts.split,opts.commit,opts.phase)
