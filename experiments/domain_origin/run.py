"""Observe unchanged native encoder states on the existing diagnostic sample."""
from pathlib import Path
import json,os,sys,time,hashlib
import torch
from torch.utils.data import DataLoader
P=Path('/kaggle/working/clip-rank');B=P/'baseline-k8-sum-branch/package';O=P/'domain-origin-v1'
sys.path.insert(0,str(B));os.environ['SBIR_DATA_ROOT']=str(P)
from native_clip import build_model
from image_data import Images
from ablation_protocol import protocol
from native_observer import LayerEvidence
from accumulator import Accumulator,observations


def digest(model):
    h=hashlib.sha256()
    for v in model.parameters():h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()


@torch.inference_mode()
def main(split,role):
    start=time.time();torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    reference=torch.load(P/'layer-evidence-v1'/(split+'-'+role+'.pt'),weights_only=True)
    paths=reference['paths'];assert len(paths)==1024
    classes=sorted(json.loads((P/'sketchy/classes.json').read_text())[split])
    labels=torch.tensor([classes.index(Path(p).parent.name) for p in paths],device='cuda')
    ck=torch.jit.load('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt',map_location='cpu')
    model=build_model(ck.state_dict()).float().cuda().eval().requires_grad_(False);del ck
    expected=json.loads((B/'config.json').read_text())['clip_parameter_sha256']
    assert digest(model)==expected
    reader=LayerEvidence(model);acc=Accumulator(classes);errors=dict(native=0.,decomposition=0.,attention=0.)
    for i,pixels in enumerate(DataLoader(Images(paths),batch_size=32,num_workers=2,shuffle=False)):
        values=reader(pixels.cuda());lo=i*32;hi=lo+len(pixels)
        error=float((values['native'].cpu()-reference['native'][lo:hi]).abs().max())
        assert error==0.,error
        acc.add(labels[lo:hi],observations(reader,values))
        errors['native']=max(errors['native'],error)
        errors['decomposition']=max(errors['decomposition'],values['decomposition_error'])
        errors['attention']=max(errors['attention'],values['attention_reconstruction_error'])
        if i%8==0:print('BATCH',split,role,i,time.time()-start,flush=True)
    mean=torch.tensor([.48145466,.4578275,.40821073],device='cuda')[None,:,None,None]
    std=torch.tensor([.26862954,.26130258,.27577711],device='cuda')[None,:,None,None]
    pixels=torch.ones(32,3,224,224,device='cuda');pixels[1]=0;pixels[2]=mean[0]
    blank={k:v[:3].cpu() for k,v in observations(reader,reader((pixels-mean)/std)).items()}
    reader.close();assert digest(model)==expected
    assert all(p.grad is None and not p.requires_grad for p in model.parameters())
    result=acc.result();result.update(blank=blank,blank_names=['white','black','clip_rgb_mean'],paths=paths,component_names=reader.component_names)
    torch.save(result,O/(split+'-'+role+'.pt'))
    report=dict(split=split,role=role,sample_count=1024,diagnostic_only=True,errors=errors,parameter_sha256=expected,protocol=protocol(),seconds=time.time()-start)
    (O/(split+'-'+role+'.json')).write_text(json.dumps(report,indent=2))
    print('COMPLETE',split,role,flush=True)


if __name__=='__main__':main(sys.argv[1],sys.argv[2])
