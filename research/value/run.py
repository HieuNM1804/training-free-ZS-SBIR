from pathlib import Path
import sys,json,hashlib,time
import torch
from torch.utils.data import DataLoader
P=Path('/kaggle/working/clip-rank');O=P/'dominant-value-mediation'
sys.path[:0]=[str(P/'contour-occupancy'),str(P/'residual-evidence-audit'),str(P/'register-mechanism-audit'),str(P/'two-mechanism-feasibility')]
from data import load
from native_clip import build_model
from dataset import Images
from pilot import digest
from intervention import Mediation
from evaluation import evaluate_all

@torch.inference_mode()
def main(split):
    assert Path('/kaggle/working').is_dir();torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    start=time.time();classes=json.loads((P/'sketchy/classes.json').read_text())[split]
    paths,ql,q=load('sketch',classes);_,gl,g=load('photo',classes)
    reference=json.loads((P/'public-vocabulary-control'/(split+'.json')).read_text())['selected_paths']
    lookup={n:i for i,n in enumerate(paths)};sel=torch.tensor([lookup[n] for n in reference])
    bank=torch.load(P/'drawing.pt',weights_only=True).cuda()
    jit=torch.jit.load('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt',map_location='cpu')
    model=build_model(jit.state_dict()).float().cuda().eval().requires_grad_(False);del jit
    before=digest(model);probe=Mediation(model,bank);features={};records={};maxima={}
    loader=DataLoader(Images(reference),batch_size=48,num_workers=2,pin_memory=True)
    for step,pixels in enumerate(loader):
        pixels=pixels.cuda();views=[]
        for flip in (0,1):
            output,record,errors=probe.encode(pixels.flip(-1) if flip else pixels)
            views.append(output)
            for name,r in record.items():
                for field,value in r.items():records.setdefault(name+'-'+field+'-'+str(flip),[]).append(value)
            for name,value in errors.items():maxima[name]=max(maxima.get(name,0.),value)
        for name in views[0]:features.setdefault(name,[]).append(torch.stack([x[name] for x in views],1).cpu())
        print('BATCH',step,flush=True)
    probe.close();after=digest(model)
    assert before==after and all(not p.requires_grad and p.grad is None for p in model.parameters());del model
    features={n:torch.cat(x) for n,x in features.items()};records={n:torch.cat(x) for n,x in records.items()}
    maxima['cache_feature_error']=float((features['native']-q[sel]).abs().max())
    torch.save(dict(features=features,records=records,selected=sel),O/(split+'-features.pt'))
    reports,metric_checks=evaluate_all(split,features,q[sel],g,ql[sel],gl,sel)
    report=dict(split=split,reports=reports,metric_checks=metric_checks,mechanism_checks=maxima,
        parameters_before=before,parameters_after=after,selected_paths=reference,seconds=time.time()-start,
        gradients=False,training=False,novelty='causal diagnostic only')
    (O/(split+'.json')).write_text(json.dumps(report,indent=2));print('DONE',split,flush=True)

if __name__=='__main__':main(sys.argv[1])
