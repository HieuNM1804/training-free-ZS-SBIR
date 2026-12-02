"""Fixed native spatial spectrum audit on Kaggle only."""
from pathlib import Path
import hashlib,json,os,sys,time
import torch
from torch.utils.data import DataLoader
P=Path('/kaggle/working/clip-rank');B=P/'baseline-k8-sum-branch/package';O=P/'spatial-spectrum-v1'
sys.path.insert(0,str(B));os.environ['SBIR_DATA_ROOT']=str(P)
from native_clip import build_model
from image_data import Images
from ablation_protocol import protocol
from spectrum_reader import SpectrumReader,profile,NAMES


def digest(model):
    h=hashlib.sha256()
    for value in model.parameters():h.update(value.detach().cpu().numpy().tobytes())
    return h.hexdigest()


@torch.inference_mode()
def main(split,role):
    start=time.time();torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    old=torch.load(P/'layer-evidence-v1'/(split+'-'+role+'.pt'),weights_only=True)
    paths=old['paths'];assert len(paths)==1024
    ck=torch.jit.load('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt',map_location='cpu')
    model=build_model(ck.state_dict()).float().cuda().eval().requires_grad_(False);del ck
    expected=json.loads((B/'config.json').read_text())['clip_parameter_sha256'];assert digest(model)==expected
    reader=SpectrumReader(model);saved={};error=0.
    constant=torch.ones(50,2,768,device='cuda',dtype=torch.float64)
    constant_profile=profile(constant)[0]
    constant_error=float(constant_profile[:,1:3].abs().max())
    assert constant_error<64*torch.finfo(torch.float64).eps
    assert constant_profile[:,3].abs().max()==0
    patterned=torch.sin(torch.arange(50*2*768,device='cuda',dtype=torch.float64)).reshape(50,2,768)
    a=profile(patterned)[0];b=profile(patterned+10)[0]
    assert float((a[:,1]-b[:,1]).abs().max())<1e-12
    for i,pixels in enumerate(DataLoader(Images(paths),batch_size=32,num_workers=2,shuffle=False)):
        native,values,err=reader(pixels.cuda());error=max(error,err)
        assert torch.equal(native.cpu(),old['native'][32*i:32*i+len(pixels)])
        for name,value in values.items():saved.setdefault(name,[]).append(value)
        if i%8==0:print('BATCH',split,role,i,time.time()-start,flush=True)
    mean=torch.tensor([.48145466,.4578275,.40821073],device='cuda')[None,:,None,None]
    std=torch.tensor([.26862954,.26130258,.27577711],device='cuda')[None,:,None,None]
    _,white,_=reader((torch.ones(32,3,224,224,device='cuda')-mean)/std)
    reader.close();assert digest(model)==expected
    torch.save(dict(paths=paths,names=NAMES,values={k:torch.cat(v) for k,v in saved.items()},white={k:v[0] for k,v in white.items()}),O/(split+'-'+role+'.pt'))
    (O/(split+'-'+role+'.json')).write_text(json.dumps(dict(split=split,role=role,samples=1024,native_exact=True,parameter_sha256=expected,parseval_error=error,protocol=protocol(),seconds=time.time()-start),indent=2))
    print('COMPLETE',split,role,flush=True)


if __name__=='__main__':main(sys.argv[1],sys.argv[2])
