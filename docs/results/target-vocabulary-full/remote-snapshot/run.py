from pathlib import Path
import sys,json,time,hashlib
import torch
P=Path('/kaggle/working/clip-rank');O=P/'target-vocabulary-full'
sys.path[:0]=[str(O),str(P/'contour-occupancy'),str(P/'residual-evidence-audit'),str(P/'runtime-recovery'),str(P/'two-mechanism-feasibility')]
import data
from native_clip import build_model
from prompts import OfflineTokenizer
from pilot import digest
from vocab import build
from evaluation import score

@torch.inference_mode()
def main(split):
    assert Path('/kaggle/working').is_dir();torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;start=time.time()
    classes=json.loads((P/'sketchy/classes.json').read_text())[split]
    data.CACHE=P/('tuberlin' if split=='tuberlin' else 'sketchy')
    paths,ql,q=data.load('sketch',classes);gpaths,gl,g=data.load('photo',classes)
    old=torch.load(P/'two-mechanism-feasibility'/('full-'+split+'.pt'),weights_only=True)
    assert torch.equal(ql,old['query_labels']) and torch.equal(gl,old['gallery_labels'])
    q=q.cuda();g=g.cuda();native={r:torch.load(P/(r+'.pt'),weights_only=True).cuda() for r in ['drawing','photo']}
    words=json.loads((P/'words.json').read_text());public=json.loads((P/'dclip-description-control/descriptors_imagenet.json').read_text())
    jit=torch.jit.load('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt',map_location='cpu')
    model=build_model(jit.state_dict()).float().cuda().eval().requires_grad_(False);del jit
    before=digest(model);banks,vocabulary=build(model,OfflineTokenizer(P),words,classes,public,native)
    after=digest(model);assert before==after and all(p.grad is None and not p.requires_grad for p in model.parameters());del model
    ids=torch.load(P/'two-mechanism-feasibility'/(split+'-banks.pt'),weights_only=True)['neighbors'].cuda()
    assert ids.shape==(len(g),64) and not (ids==torch.arange(len(g),device='cuda')[:,None]).any()
    reports,saved,checks=score(q,g,ql,gl,banks,ids,split)
    for new,prior in [('baseline','native'),('baseline_donor64','native_donor64')]:
        error=float((saved[new+'_ap']-old[prior+'_ap']).abs().max());checks[new]['old_full_ap_error']=error;assert error<2e-6
    torch.save(dict(**saved,query_labels=ql,gallery_labels=gl),O/(split+'.pt'))
    torch.save({k:{r:v.cpu() for r,v in b.items()} for k,b in banks.items()},O/(split+'-banks.pt'))
    report=dict(split=split,queries=len(q),gallery=len(g),reports=reports,checks=checks,vocabulary=vocabulary,parameter_hash_before=before,parameter_hash_after=after,query_paths_sha256=hashlib.sha256(json.dumps(paths).encode()).hexdigest(),gallery_paths_sha256=hashlib.sha256(json.dumps(gpaths).encode()).hexdigest(),seconds=time.time()-start,training=False,gradients=False,construction_uses_instance_labels=False,novelty='low; authorized target-name baseline confirmation')
    (O/(split+'.json')).write_text(json.dumps(report,indent=2));print('DONE',split,flush=True)

if __name__=='__main__':
    for split in sys.argv[1:]:main(split)
