"""Label-aware candidate-set analysis, never a deployable retrieval method."""
from pathlib import Path
import json,os,sys,time,hashlib
import torch
P=Path('/kaggle/working/clip-rank');B=P/'baseline-k8-sum-branch/package';O=P/'vocabulary-distraction-v1'
sys.path.insert(0,str(B));os.environ['SBIR_DATA_ROOT']=str(P)
from native_clip import build_model
from original_data import load_split
from ablation_protocol import protocol
from vocabulary_encoder import banks,digest
from distraction_analysis import analyze


@torch.inference_mode()
def main(split):
    start=time.time();torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    _,g,_,_,coverage=load_split(split)
    classes=sorted(json.loads((P/'sketchy/classes.json').read_text())[split])
    old=torch.load(P/'layer-evidence-v1'/(split+'-sketch.pt'),weights_only=True)
    prior=torch.load(P/'mlp-gate-v1'/(split+'-evidence.pt'),weights_only=True)
    assert old['paths']==prior['paths']
    q=old['native'].cuda();ql=torch.tensor([classes.index(Path(p).parent.name) for p in old['paths']])
    photo_paths=[];root=P/('tuberlin' if split=='tuberlin' else 'sketchy')
    for i in range(4):
        paths,_,extra=torch.load(root/f'tu-photo-{i}.pt',weights_only=True);assert extra is None
        photo_paths.extend(p for p in paths if Path(p).parent.name in classes)
    assert len(photo_paths)==len(g)
    assert hashlib.sha256('\n'.join(photo_paths).encode()).hexdigest()==coverage['photo']['path_sha256']
    gl=torch.tensor([classes.index(Path(p).parent.name) for p in photo_paths])
    ck=torch.jit.load('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt',map_location='cpu')
    model=build_model(ck.state_dict()).float().cuda().eval().requires_grad_(False);del ck
    expected=json.loads((B/'config.json').read_text())['clip_parameter_sha256'];assert digest(model)==expected
    text,truth,words,errors=banks(model,P,B,classes);assert digest(model)==expected
    sketch,se=analyze(q,ql,text['source'],truth,words,classes,prior['results']['native']['ap'])
    photo,pe=analyze(g,gl,text['target'],truth,words,classes)
    report=dict(split=split,full_benchmark=False,diagnostic_only=True,inference_eligible=False,classes=classes,sketch=sketch,photo=photo,bank_reconstruction=errors,parameter_sha256=expected,protocol=protocol(),seconds=time.time()-start)
    (O/(split+'.json')).write_text(json.dumps(report,indent=2))
    torch.save(dict(sketch=se,photo=pe,paths=old['paths'],class_to_public=truth.cpu()),O/(split+'-evidence.pt'))
    print('COMPLETE',split,json.dumps(report),flush=True)


if __name__=='__main__':main(sys.argv[1])
