"""Pairwise candidate gates with frozen text-based retrieval."""
from pathlib import Path
import json,os,sys,time,hashlib
import torch
P=Path('/kaggle/working/clip-rank');B=P/'baseline-k8-sum-branch/package';O=P/'pair-gate-v1'
sys.path.insert(0,str(B));os.environ['SBIR_DATA_ROOT']=str(P)
from native_clip import build_model
from original_data import load_split
from gate_reader import GateReader
from extract import observe
from extract_gallery import extract
from native_posterior import NativePosterior
from pair_reader import pair_scores,take
from pair_evaluation import evaluate


def digest(model):
    h=hashlib.sha256()
    for x in model.parameters():h.update(x.detach().cpu().numpy().tobytes())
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
    qgpu={k:v.cuda() for k,v in q.items() if k in ['native','y','z','gate']}
    gates,cache_error,paths=extract(reader,P,split,g,coverage)
    raw=torch.load(B/'raw-text-bank.pt',weights_only=True,map_location='cuda')
    bridge=NativePosterior(torch.load(B/'constants.pt',weights_only=True,map_location='cuda'),raw['source'],100.)
    scores=torch.empty(1024,len(g));check=0.
    for lo in range(0,len(g),128):
        hi=min(lo+128,len(g))
        for begin in range(0,1024,16):
            end=min(begin+16,1024)
            values=pair_scores(reader,bridge,take(qgpu,slice(begin,end)),gates[lo:hi],g[lo:hi])
            scores[begin:end,lo:hi]=values.cpu()
            if lo==0 and begin==0:
                one=pair_scores(reader,bridge,take(qgpu,slice(0,1)),gates[:1],g[:1])
                check=float((one[0,0]-values[0,0]).abs());assert check<2e-5
        if lo%2048==0:print('PAIRS',split,hi,len(g),time.time()-start,flush=True)
    reader.close();assert digest(model)==expected
    evaluate(split,scores,qgpu,bridge,g,ql,gl,coverage,paths,cache_error,check,expected,start)


if __name__=='__main__':main(sys.argv[1])
