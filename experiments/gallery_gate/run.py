"""Frozen query text with candidate MLP gates supplied by the sketch."""
from pathlib import Path
import hashlib,json,os,sys,time
import torch
from torch.utils.data import DataLoader
from torch.nn.functional import cosine_similarity
P=Path('/kaggle/working/clip-rank');B=P/'baseline-k8-sum-branch/package';O=P/'gallery-gate-v1'
sys.path.insert(0,str(B));os.environ['SBIR_DATA_ROOT']=str(P)
from native_clip import build_model
from image_data import Images
from original_data import load_split
from gate_reader import GateReader
from extract import observe
from native_posterior import NativePosterior
from gallery_reader import scores
from gallery_evaluation import evaluate


def digest(model):
    h=hashlib.sha256()
    for p in model.parameters():h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()


@torch.inference_mode()
def main(split):
    start=time.time();torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    _,g,ql,gl,coverage=load_split(split)
    classes=sorted(json.loads((P/'sketchy/classes.json').read_text())[split])
    ck=torch.jit.load('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt',map_location='cpu')
    model=build_model(ck.state_dict()).float().cuda().eval().requires_grad_(False);del ck
    expected=json.loads((B/'config.json').read_text())['clip_parameter_sha256'];assert digest(model)==expected
    reader=GateReader(model);q=observe(reader,P,split,'sketch',classes)
    raw=torch.load(B/'raw-text-bank.pt',map_location='cuda',weights_only=True)
    bridge=NativePosterior(torch.load(B/'constants.pt',map_location='cuda',weights_only=True),raw['source'],100.)
    text=bridge(q['native'].cuda());gate=q['gate'].cuda()
    prior=torch.load(P/'mlp-gate-v1'/(split+'-evidence.pt'),weights_only=True)
    white=prior['white_gate'].cuda()
    root=P/('tuberlin' if split=='tuberlin' else 'sketchy');paths=[]
    for i in range(4):
        names,_,extra=torch.load(root/f'tu-photo-{i}.pt',weights_only=True);assert extra is None
        paths.extend(p for p in names if Path(p).parent.name in classes)
    assert hashlib.sha256('\n'.join(paths).encode()).hexdigest()==coverage['photo']['path_sha256']
    from gallery_compute import compute
    outputs,errors=compute(reader,text,gate,white,g,paths)
    reader.close();assert digest(model)==expected
    evaluate(split,outputs,text,g,ql,gl,coverage,q,errors,expected,start)


if __name__=='__main__':main(sys.argv[1])
