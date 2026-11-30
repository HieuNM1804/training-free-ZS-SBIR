"""Fixed DCLIP adaptation and matched domain/normalization controls."""
from pathlib import Path
import sys,json,hashlib,time
import torch
from torch.nn.functional import normalize
P=Path('/kaggle/working/clip-rank');O=P/'dclip-description-control'
sys.path.insert(0,str(P/'contour-occupancy'))
from data import load,evaluate,summary

def posteriors(x,banks,native,sketch=False):
    outputs={};bankmap=dict(baseline=native,own=banks['own'],permuted=banks['permuted'],
        norm_only=native*banks['own'].norm(dim=1,keepdim=True),unit_mean=normalize(banks['own'],dim=1))
    for name,bank in bankmap.items():
        p=(100*x@bank.cuda().T).softmax(-1)
        outputs[name]=p.mean(1) if sketch else p
    return outputs

CONDITIONS={'baseline':('baseline','baseline'),'dclip':('own','own'),
    'sketch_only':('own','baseline'),'photo_only':('baseline','own'),
    'permuted':('permuted','permuted'),'norm_only':('norm_only','norm_only'),'unit_mean':('unit_mean','unit_mean')}

@torch.inference_mode()
def main(split):
    assert Path('/kaggle/working').is_dir();torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    while not all((O/(r+'-encode.json')).exists() for r in ('drawing','photo')):time.sleep(2)
    start=time.time();classes=json.loads((P/'sketchy/classes.json').read_text())[split]
    paths,ql,q=load('sketch',classes);_,gl,g=load('photo',classes)
    expected=json.loads((O/('reference-'+split+'.json')).read_text())['selected_paths']
    lookup={name:i for i,name in enumerate(paths)};assert len(lookup)==len(paths)
    selected=torch.tensor([lookup[name] for name in expected]);q=q[selected].cuda();ql=ql[selected];g=g.cuda()
    assert [paths[i] for i in selected.tolist()]==expected
    d=torch.load(O/'drawing-bank.pt',weights_only=True);p=torch.load(O/'photo-bank.pt',weights_only=True)
    qp=posteriors(q,d,torch.load(P/'drawing.pt',weights_only=True),True)
    gp=posteriors(g,p,torch.load(P/'photo.pt',weights_only=True))
    results={};saved=dict(selected=selected,query_labels=ql,gallery_labels=gl);base=None
    for name,(qn,gn) in CONDITIONS.items():
        ap,precision=evaluate(qp[qn],gp[gn],ql,gl,split);results[name]=summary(ap,precision,base)
        saved[name+'_ap']=ap;saved[name+'_precision']=precision
        if base is None:base=ap
        print(name,json.dumps(results[name]),flush=True)
    torch.save(saved,O/(split+'.pt'))
    out=dict(split=split,reports=results,queries=len(q),gallery=len(g),matched_words=len(d['matched']),
        seconds=time.time()-start,novelty='low; DCLIP adaptation',gradients=False,training=False,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),selected_paths=[paths[i] for i in selected.tolist()])
    (O/(split+'.json')).write_text(json.dumps(out,indent=2));print('DONE',split,flush=True)

if __name__=='__main__':main(sys.argv[1])
