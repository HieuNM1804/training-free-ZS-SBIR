"""Single frozen model; final MLP gate interventions only."""
from pathlib import Path
import hashlib,json,os,sys,time
import torch
P=Path('/kaggle/working/clip-rank');B=P/'baseline-k8-sum-branch/package';O=P/'mlp-gate-v1'
sys.path.insert(0,str(B));os.environ['SBIR_DATA_ROOT']=str(P)
from native_clip import build_model
from gate_reader import GateReader
from extract import observe
from gate_evaluation import evaluate


def digest(model):
    h=hashlib.sha256()
    for x in model.parameters():h.update(x.detach().cpu().numpy().tobytes())
    return h.hexdigest()


@torch.inference_mode()
def main(split):
    start=time.time();torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    classes=sorted(json.loads((P/'sketchy/classes.json').read_text())[split])
    ck=torch.jit.load('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt',map_location='cpu')
    model=build_model(ck.state_dict()).float().cuda().eval().requires_grad_(False);del ck
    expected=json.loads((B/'config.json').read_text())['clip_parameter_sha256'];assert digest(model)==expected
    reader=GateReader(model);q=observe(reader,P,split,'sketch',classes);photo=observe(reader,P,split,'photo',classes)
    mean=torch.tensor([.48145466,.4578275,.40821073],device='cuda')[None,:,None,None]
    std=torch.tensor([.26862954,.26130258,.27577711],device='cuda')[None,:,None,None]
    white,_=reader((torch.ones(32,3,224,224,device='cuda')-mean)/std)
    evaluate(reader,q,photo,white['gate'][0],classes,split,start)
    reader.close();assert digest(model)==expected
    assert all(p.grad is None and not p.requires_grad for p in model.parameters())
    (O/(split+'-verified.json')).write_text(json.dumps(dict(parameter_sha256=expected,unchanged=True)))


if __name__=='__main__':main(sys.argv[1])
