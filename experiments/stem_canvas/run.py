"""Run a fixed final-block patch decomposition on the original image sample."""
from pathlib import Path
import hashlib,json,os,sys,time
import torch
from torch.utils.data import DataLoader
P=Path('/kaggle/working/clip-rank');B=P/'baseline-k8-sum-branch/package';O=P/'stem-canvas-v1'
sys.path.insert(0,str(B));os.environ['SBIR_DATA_ROOT']=str(P)
from native_clip import build_model
from image_data import Images
from stem_reader import StemReader
from stem_evaluation import evaluate


def digest(model):
    h=hashlib.sha256()
    for x in model.parameters():h.update(x.detach().cpu().numpy().tobytes())
    return h.hexdigest()


@torch.inference_mode()
def main(split):
    start=time.time();torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    old=torch.load(P/'layer-evidence-v1'/(split+'-sketch.pt'),weights_only=True)
    paths=old['paths'];assert len(paths)==1024
    ck=torch.jit.load('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt',map_location='cpu')
    model=build_model(ck.state_dict()).float().cuda().eval().requires_grad_(False);del ck
    expected=json.loads((B/'config.json').read_text())['clip_parameter_sha256'];assert digest(model)==expected
    reader=StemReader(model)
    mean=torch.tensor([.48145466,.4578275,.40821073],device='cuda')[None,:,None,None]
    std=torch.tensor([.26862954,.26130258,.27577711],device='cuda')[None,:,None,None]
    reader.set_white((torch.ones(32,3,224,224,device='cuda')-mean)/std)
    features={};errors={}
    for i,pixels in enumerate(DataLoader(Images(paths),batch_size=32,num_workers=2,shuffle=False)):
        output,checks=reader(pixels.cuda())
        assert torch.equal(output['native'].cpu(),old['native'][32*i:32*i+len(pixels)])
        for key,value in output.items():features.setdefault(key,[]).append(value.cpu())
        for key,value in checks.items():errors[key]=max(errors.get(key,0.),value)
        if i%8==0:print('BATCH',split,i,time.time()-start,flush=True)
    torch.save(dict(values=torch.cat(reader.statistics),paths=paths,names=['pre_ln_white_distance','post_ln_white_distance','occupied_fraction']),O/(split+'-stem-statistics.pt'))
    reader.close();assert digest(model)==expected
    features={k:torch.cat(v) for k,v in features.items()}
    evaluate(split,features,paths,errors,expected,start)


if __name__=='__main__':main(sys.argv[1])
