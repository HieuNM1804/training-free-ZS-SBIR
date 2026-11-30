from pathlib import Path
import sys,json,time,hashlib
import torch
P=Path('/kaggle/working/clip-rank');O=P/'two-mechanism-feasibility'
sys.path[:0]=[str(P/'contour-occupancy'),str(P/'residual-evidence-audit'),str(P/'runtime-recovery')]
from data import load,evaluate,summary
from native_clip import build_model
from prompts import OfflineTokenizer
from waffle_prompts import descriptor_sets,sentence
from banks import build_banks,neighbors,donor_mean
from report import interactions

def digest(model):
    h=hashlib.sha256()
    for p in model.parameters():h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()

@torch.inference_mode()
def main(split):
    assert Path('/kaggle/working').is_dir();torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    start=time.time();classes=json.loads((P/'sketchy/classes.json').read_text())[split]
    paths,ql,q=load('sketch',classes);_,gl,g=load('photo',classes)
    reference=json.loads((P/'dclip-description-control'/('reference-'+split+'.json')).read_text())['selected_paths']
    lookup={p:i for i,p in enumerate(paths)};selected=torch.tensor([lookup[p] for p in reference])
    q=q[selected].cuda();ql=ql[selected];g=g.cuda()
    native={r:torch.load(P/(r+'.pt'),weights_only=True).cuda() for r in ('drawing','photo')}
    words=json.loads((P/'words.json').read_text());desc=descriptor_sets(words)['words']
    jit=torch.jit.load('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt',map_location='cpu')
    model=build_model(jit.state_dict()).float().cuda().eval().requires_grad_(False);del jit
    before=digest(model);banks,context=build_banks(model,OfflineTokenizer(P),words,g,native,desc,sentence)
    after=digest(model);assert before==after and all(not p.requires_grad and p.grad is None for p in model.parameters())
    del model;torch.cuda.empty_cache();ids=neighbors(g)
    saved=dict(selected=selected,query_labels=ql,gallery_labels=gl);reports={};base=None
    for name,bank in banks.items():
        qp=(100*q@bank['drawing'].T).softmax(-1).mean(1);gp=(100*g@bank['photo'].T).softmax(-1)
        for suffix,photo in [('',gp),('_donor64',donor_mean(gp,ids))]:
            key=name+suffix;ap,precision=evaluate(qp,photo,ql,gl,split)
            reports[key]=summary(ap,precision,base);saved[key+'_ap']=ap;saved[key+'_precision']=precision
            if base is None:base=ap
            print(key,json.dumps(reports[key]),flush=True)
    torch.save(saved,O/(split+'.pt'))
    torch.save(dict(banks={k:{r:v.cpu() for r,v in b.items()} for k,b in banks.items()},neighbors=ids.cpu()),O/(split+'-banks.pt'))
    report=dict(split=split,reports=reports,interactions=interactions(saved),selected_paths=reference,contexts=context,
        descriptors=desc,parameters_before=before,parameters_after=after,gradients=False,training=False,seconds=time.time()-start,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),novelty='low; performance feasibility only')
    (O/(split+'.json')).write_text(json.dumps(report,indent=2));print('DONE',split,flush=True)

if __name__=='__main__':main(sys.argv[1])
