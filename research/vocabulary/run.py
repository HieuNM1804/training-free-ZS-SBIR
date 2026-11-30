from pathlib import Path
import sys,json,time,hashlib
import torch
P=Path('/kaggle/working/clip-rank');O=P/'semantic-vocabulary-bottleneck'
sys.path[:0]=[str(P/'contour-occupancy'),str(P/'residual-evidence-audit'),str(P/'runtime-recovery'),str(P/'two-mechanism-feasibility')]
import data
from native_clip import build_model
from prompts import OfflineTokenizer
from pilot import digest
from vocab import build
from evaluation import score

@torch.inference_mode()
def main(split):
    assert Path('/kaggle/working').is_dir();torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    start=time.time();classes=json.loads((P/'sketchy/classes.json').read_text())[split]
    data.CACHE=P/('tuberlin' if split=='tuberlin' else 'sketchy')
    paths,ql,q=data.load('sketch',classes);_,gl,g=data.load('photo',classes)
    if split=='tuberlin':selected=torch.randperm(len(q),generator=torch.Generator().manual_seed(42))[:768]
    else:
        reference=json.loads((P/'dclip-description-control'/('reference-'+split+'.json')).read_text())['selected_paths']
        lookup={name:i for i,name in enumerate(paths)};selected=torch.tensor([lookup[n] for n in reference])
    q=q[selected].cuda();ql=ql[selected];g=g.cuda()
    native={r:torch.load(P/(r+'.pt'),weights_only=True).cuda() for r in ('drawing','photo')}
    words=json.loads((P/'words.json').read_text());public=json.loads((P/'dclip-description-control/descriptors_imagenet.json').read_text())
    jit=torch.jit.load('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt',map_location='cpu')
    model=build_model(jit.state_dict()).float().cuda().eval().requires_grad_(False);del jit
    before=digest(model);banks,vocabulary=build(model,OfflineTokenizer(P),words,classes,public,native)
    after=digest(model);assert before==after and all(not p.requires_grad and p.grad is None for p in model.parameters())
    del model
    ids=torch.load(P/'two-mechanism-feasibility'/(split+'-banks.pt'),weights_only=True)['neighbors'].cuda()
    reports,saved,checks=score(q,g,ql,gl,banks,ids,split)
    torch.save(dict(**saved,selected=selected,query_labels=ql,gallery_labels=gl),O/(split+'.pt'))
    report=dict(split=split,reports=reports,verification=checks,vocabulary=vocabulary,
        selected_paths=[paths[i] for i in selected.tolist()],parameters_before=before,parameters_after=after,
        gradients=False,training=False,seconds=time.time()-start,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (O/(split+'.json')).write_text(json.dumps(report,indent=2));print('DONE',split,flush=True)

if __name__=='__main__':
    for split in sys.argv[1:]:main(split)
