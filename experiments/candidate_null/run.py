"""Measure candidate-conditioned scores when the sketch is a fixed blank."""
from pathlib import Path
import hashlib,json,os,sys,time
import torch
from torch.utils.data import DataLoader
P=Path('/kaggle/working/clip-rank');B=P/'baseline-k8-sum-branch/package';O=P/'candidate-null-v1'
sys.path.insert(0,str(B));os.environ['SBIR_DATA_ROOT']=str(P)
from native_clip import build_model
from image_data import Images
from original_data import load_split
from gate_reader import GateReader
from native_posterior import NativePosterior
from pair_reader import pair_scores
from null_evaluation import evaluate


def digest(model):
    h=hashlib.sha256()
    for value in model.parameters():h.update(value.detach().cpu().numpy().tobytes())
    return h.hexdigest()


@torch.inference_mode()
def main(split):
    start=time.time();torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    _,g,ql,gl,coverage=load_split(split)
    old=torch.load(P/'pair-gate-v1'/(split+'-evidence.pt'),weights_only=True)
    preview=old['score_preview'];assert preview.stride()==(len(g),1) and preview.storage_offset()==0
    assert preview.untyped_storage().nbytes()==1024*len(g)*4
    scores=preview.as_strided((1024,len(g)),(len(g),1))
    assert torch.equal(scores[:32,:32],preview)
    ck=torch.jit.load('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt',map_location='cpu')
    model=build_model(ck.state_dict()).float().cuda().eval().requires_grad_(False);del ck
    expected=json.loads((B/'config.json').read_text())['clip_parameter_sha256'];assert digest(model)==expected
    reader=GateReader(model)
    mean=torch.tensor([.48145466,.4578275,.40821073],device='cuda')[None,:,None,None]
    std=torch.tensor([.26862954,.26130258,.27577711],device='cuda')[None,:,None,None]
    blank,_=reader((torch.ones(32,3,224,224,device='cuda')-mean)/std)
    blank={k:v[:1].clone() for k,v in blank.items()}
    raw=torch.load(B/'raw-text-bank.pt',map_location='cuda',weights_only=True)
    bridge=NativePosterior(torch.load(B/'constants.pt',map_location='cuda',weights_only=True),raw['source'],100.)
    null=torch.empty(len(g));error=0.
    for i,pixels in enumerate(DataLoader(Images(old['gallery_paths']),batch_size=32,num_workers=2,shuffle=False)):
        photo,_=reader(pixels.cuda());lo=32*i;hi=lo+len(pixels)
        error=max(error,float((photo['native']-g[lo:hi]).abs().max()));assert error<1e-5
        null[lo:hi]=pair_scores(reader,bridge,blank,photo['gate'],g[lo:hi])[0].cpu()
        if i%128==0:print('NULL_GALLERY',split,hi,len(g),flush=True)
    reader.close();assert digest(model)==expected
    evaluate(split,scores,null,old,g,ql,gl,coverage,error,expected,start)


if __name__=='__main__':main(sys.argv[1])
